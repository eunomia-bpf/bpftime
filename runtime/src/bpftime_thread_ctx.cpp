/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_thread_ctx.hpp"
#include <atomic>
#include <cstring>
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "bpftime_config.hpp"
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <utility>
#ifdef BPFTIME_BUILD_WITH_LIBBPF
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#endif
#endif
#include <pthread.h>

namespace bpftime
{
#if defined(__linux__)
#define BPFTIME_IE_TLS __attribute__((tls_model("initial-exec")))
#else
#define BPFTIME_IE_TLS
#endif
thread_local bpftime_thread_ctx *g_thread_ctx BPFTIME_IE_TLS = nullptr;
// Independent static-TLS reentrancy guard for the cold binding path.
thread_local uint32_t g_thread_ctx_reentry BPFTIME_IE_TLS = 0;
#undef BPFTIME_IE_TLS

namespace
{
// 4096 fixed slots in ordinary demand-paged .bss (each slot is a 64 KiB task
// region plus a 128-byte header, a ~256 MiB virtual reservation in total):
// zero on disk, no mmap/malloc/lock, and only touched pages take resident
// memory, so a typical thread residents just a few pages. Every object below
// is zero-initialized.
constexpr uint32_t kMaxSlots = 4096;
constexpr uint64_t kTagMask = 0xFFFFFFFFULL << 32; // high 32 bits: ABA tag
constexpr uint64_t kTagIncrement = 1ULL << 32;
alignas(64) bpftime_thread_ctx g_slots[kMaxSlots];
std::atomic<uint32_t> g_bump{ 0 };
// Low word: freelist head as slot index + 1 (0 = empty); high word: ABA tag.
std::atomic<uint64_t> g_free_head{ 0 };
std::atomic<uint64_t> g_overflow{ 0 };
pthread_key_t g_key;
bool g_key_created = false;
pthread_once_t g_key_once = PTHREAD_ONCE_INIT;

bpftime_thread_ctx *exiting_sentinel() noexcept
{
	return reinterpret_cast<bpftime_thread_ctx *>(
		static_cast<uintptr_t>(1));
}
// Pointer arithmetic, not a stored index: recycled slots are memset to zero.
uint32_t slot_index_of(const bpftime_thread_ctx *ctx) noexcept
{
	return static_cast<uint32_t>(ctx - g_slots);
}
bool cas_free_head(uint64_t &expected, uint32_t new_low) noexcept
{
	uint64_t desired = ((expected & kTagMask) + kTagIncrement) | new_low;
	return g_free_head.compare_exchange_weak(expected, desired,
						 std::memory_order_acq_rel,
						 std::memory_order_acquire);
}
void push_free_slot(uint32_t index) noexcept
{
	uint64_t head = g_free_head.load(std::memory_order_acquire);
	do {
		__atomic_store_n(&g_slots[index].next_free,
				 static_cast<uint32_t>(head), __ATOMIC_RELAXED);
	} while (!cas_free_head(head, index + 1u));
}
bpftime_thread_ctx *pop_free_slot() noexcept
{
	uint64_t head = g_free_head.load(std::memory_order_acquire);
	while (static_cast<uint32_t>(head) != 0) {
		auto &slot = g_slots[static_cast<uint32_t>(head) - 1u];
		uint32_t next =
			__atomic_load_n(&slot.next_free, __ATOMIC_RELAXED);
		if (cas_free_head(head, next))
			return &slot;
	}
	return nullptr;
}
uint32_t reentry_enter() noexcept
{
	return ++g_thread_ctx_reentry;
}
void reentry_leave() noexcept
{
	if (g_thread_ctx_reentry != 0)
		--g_thread_ctx_reentry;
}
// pthread key destructor: block re-entry during teardown, recycle zeroed.
void destroy_thread_ctx(void *ptr) noexcept
{
	g_thread_ctx = exiting_sentinel();
	if (ptr == nullptr)
		return;
	auto *ctx = static_cast<bpftime_thread_ctx *>(ptr);
	uint32_t index = slot_index_of(ctx);
	std::memset(ctx, 0, sizeof(*ctx));
	push_free_slot(index);
}
void create_key() noexcept
{
	g_key_created = pthread_key_create(&g_key, destroy_thread_ctx) == 0;
}
} // namespace

bpftime_thread_ctx *get_thread_ctx() noexcept
{
	if (auto *ctx = current_thread_ctx_if_present())
		return ctx;
	if (g_thread_ctx == exiting_sentinel() || g_thread_ctx_reentry != 0)
		return nullptr;
	// Fail open when a hook re-enters through the glibc allocation in the
	// cold binding instead of recursing into this function.
	struct reentry_guard {
		reentry_guard() noexcept
		{
			(void)reentry_enter();
		}
		~reentry_guard() noexcept
		{
			reentry_leave();
		}
	} guard;
	pthread_once(&g_key_once, create_key);
	if (!g_key_created)
		return nullptr;
	bpftime_thread_ctx *ctx = pop_free_slot();
	if (ctx == nullptr) {
		// Check before bumping so failed calls can never wrap onto a
		// live slot index once the fixed pool is exhausted.
		if (g_bump.load(std::memory_order_relaxed) >= kMaxSlots) {
			g_overflow.fetch_add(1, std::memory_order_relaxed);
			return nullptr;
		}
		uint32_t index = g_bump.fetch_add(1, std::memory_order_relaxed);
		if (index >= kMaxSlots) {
			g_overflow.fetch_add(1, std::memory_order_relaxed);
			return nullptr;
		}
		ctx = &g_slots[index];
	}
	if (pthread_setspecific(g_key, ctx) != 0) {
		uint32_t index = slot_index_of(ctx);
		std::memset(ctx, 0, sizeof(*ctx));
		push_free_slot(index);
		return nullptr;
	}
	g_thread_ctx = ctx;
	return ctx;
}
uint64_t thread_ctx_overflow_count() noexcept
{
	return g_overflow;
}
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#ifdef BPFTIME_BUILD_WITH_LIBBPF
namespace
{
// Read a whole file through raw syscalls and return a malloc'd buffer (the
// caller frees it). This also runs inside the LD_PRELOADed syscall server,
// whose open/openat/fopen/mmap are interposed and would re-enter the file
// redirect logic; a direct syscall bypasses every interposer. Cold one-time
// path only.
uint8_t *read_btf_file_raw(const char *path, size_t *out_size) noexcept
{
	struct stat st;
	if (syscall(SYS_newfstatat, AT_FDCWD, path, &st, 0) != 0 ||
	    st.st_size <= 0 || (uint64_t)st.st_size > 16ULL * 1024 * 1024)
		return nullptr;
	const size_t cap = static_cast<size_t>(st.st_size);
	long fd = syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return nullptr;
	auto *buf = static_cast<uint8_t *>(malloc(cap));
	if (buf == nullptr) {
		syscall(SYS_close, fd);
		return nullptr;
	}
	size_t done = 0;
	while (done < cap) {
		long n = syscall(SYS_read, fd, buf + done, cap - done);
		if (n > 0)
			done += static_cast<size_t>(n);
		else if (n == 0)
			break;
		else if (errno != EINTR)
			break;
	}
	syscall(SYS_close, fd);
	if (done != cap) {
		free(buf);
		return nullptr;
	}
	*out_size = cap;
	return buf;
}

// Byte offset of member `name` in struct/union `type_id`, looking through
// anonymous members. On success *member_type is the member's resolved type.
long btf_member_byte_offset(const struct btf *btf, int type_id,
			    const char *name, int *member_type) noexcept
{
	const struct btf_type *type = btf__type_by_id(btf, type_id);
	if (type == nullptr || (BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT &&
				BTF_INFO_KIND(type->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *member =
		reinterpret_cast<const struct btf_member *>(type + 1);
	const uint32_t member_count = BTF_INFO_VLEN(type->info);
	for (uint32_t i = 0; i < member_count; i++, member++) {
		const uint32_t bit_offset =
			BTF_INFO_KFLAG(type->info) ?
				BTF_MEMBER_BIT_OFFSET(member->offset) :
				member->offset;
		const long offset = static_cast<long>(bit_offset / 8);
		const int resolved = btf__resolve_type(btf, member->type);
		const char *member_name =
			btf__name_by_offset(btf, member->name_off);
		if (member_name != nullptr && member_name[0] != '\0') {
			if (strcmp(member_name, name) != 0)
				continue;
			*member_type = resolved;
			return offset;
		}
		const long inner = btf_member_byte_offset(btf, resolved, name,
							  member_type);
		if (inner >= 0)
			return offset + inner;
	}
	return -1;
}

bool offset_fits(long offset, unsigned width) noexcept
{
	return offset >= 0 &&
	       static_cast<size_t>(offset) + width <= kTaskStorageSize;
}
} // namespace
#endif

namespace
{
// Immutable synthetic defaults. Re-entrant callers during the first
// resolution return this constant, so they never read the slot the resolver
// is writing and there is no data race on the published object.
constexpr current_task_btf_layout k_synthetic_fallback{
	false,
	static_cast<uint32_t>(offsetof(bpftime_task_struct, pid)),
	static_cast<uint32_t>(offsetof(bpftime_task_struct, tgid)),
	static_cast<uint32_t>(offsetof(bpftime_task_struct, tpbase)),
};
// Published once, before the ready state's release store. Readers only reach
// it after an acquire load observes ready, which establishes happens-before.
current_task_btf_layout g_btf_layout = k_synthetic_fallback;
// 0=uninit, 1=resolving (also the re-entrancy gate), 2=ready
std::atomic<uint8_t> g_btf_layout_state{ 0 };
// Set only on the single thread that owns the in-flight resolution. The
// resolver's interposed malloc/openat/mmap can re-enter this function on the
// same thread; those nested calls take the immutable synthetic fallback
// instead of waiting on a publication they are themselves blocking. It stays
// false on every other thread, so concurrent callers wait for one shared
// layout rather than observing a transient per-thread synthetic offset.
thread_local bool g_btf_layout_in_resolve = false;

current_task_btf_layout resolve_btf_layout(const char *host_btf_path) noexcept
{
	// Start from the fixed 128-byte layout that byte-for-byte matches the
	// synthetic BTF the syscall server serves as a fallback.
	current_task_btf_layout result = k_synthetic_fallback;
#ifdef BPFTIME_BUILD_WITH_LIBBPF
	size_t btf_size = 0;
	uint8_t *btf_bytes = read_btf_file_raw(host_btf_path, &btf_size);
	if (btf_bytes != nullptr) {
		struct btf *btf = btf__new(btf_bytes,
					   static_cast<__u32>(btf_size));
		free(btf_bytes);
		if (btf != nullptr && libbpf_get_error(btf) == 0) {
#if defined(__x86_64__)
			const char *tp_path[] = { "thread", "fsbase" };
#else
			const char *tp_path[] = { "thread", "uw", "tp_value" };
#endif
			// Kernel BTF may hold several task_struct structs
			// (empty forwards on older kernels), so scan every
			// non-empty candidate.
			for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
				const struct btf_type *type =
					btf__type_by_id(btf, id);
				if (type == nullptr ||
				    BTF_INFO_KIND(type->info) !=
					    BTF_KIND_STRUCT ||
				    BTF_INFO_VLEN(type->info) == 0)
					continue;
				const char *name = btf__name_by_offset(
					btf, type->name_off);
				if (name == nullptr ||
				    strcmp(name, "task_struct") != 0)
					continue;
				long host_pid = -1, host_tgid = -1;
				for (auto field :
				     { std::pair{ "pid", &host_pid },
				       std::pair{ "tgid", &host_tgid } }) {
					int member_type = 0;
					long offset = btf_member_byte_offset(
						btf, (int)id, field.first,
						&member_type);
					if (offset >= 0 &&
					    btf__resolve_size(
						    btf, member_type) ==
						    (int)sizeof(uint32_t))
						*field.second = offset;
				}
				long host_tpbase = 0;
				int type_id = static_cast<int>(id);
				for (const char *member : tp_path) {
					long m = btf_member_byte_offset(
						btf, type_id, member,
						&type_id);
					if (m < 0) {
						host_tpbase = -1;
						break;
					}
					host_tpbase += m;
				}
				// Use the host layout only when every field
				// we write fits the fixed slot, so a served
				// host offset can never point past the task
				// region.
				if (offset_fits(host_tpbase,
						sizeof(void *)) &&
				    offset_fits(host_pid,
						sizeof(uint32_t)) &&
				    offset_fits(host_tgid,
						sizeof(uint32_t))) {
					result.use_host_btf = true;
					result.pid_off =
						static_cast<uint32_t>(
							host_pid);
					result.tgid_off =
						static_cast<uint32_t>(
							host_tgid);
					result.tpbase_off =
						static_cast<uint32_t>(
							host_tpbase);
					break;
				}
			}
			btf__free(btf);
		}
	}
#else
	(void)host_btf_path;
#endif
	// Documented expert override: relocate only the thread-pointer slot.
	// The host-vs-synthetic decision and the pid/tgid offsets stay
	// BTF-derived; the syscall server reads use_host_btf only, so the BTF
	// it serves is unaffected by this override.
	const auto &config = get_agent_bootstrap_config();
	if (config.has_system_analysis_tpbase_offset &&
	    config.system_analysis_tpbase_offset <=
		    kTaskStorageSize - sizeof(void *))
		result.tpbase_off = static_cast<uint32_t>(
			config.system_analysis_tpbase_offset);
	return result;
}
} // namespace

const current_task_btf_layout &
bpftime_resolve_current_task_btf_layout(const char *host_btf_path) noexcept
{
	uint8_t state = g_btf_layout_state.load(std::memory_order_acquire);
	if (state == 2)
		return g_btf_layout;
	// Same-thread re-entrancy: this thread owns the in-flight resolution and
	// an interposed malloc/openat/mmap it triggered nested back into here.
	// Hand back the immutable synthetic fallback so a nested call never waits
	// on a ready transition that cannot happen until this very call returns.
	if (g_btf_layout_in_resolve)
		return k_synthetic_fallback;
	if (state == 0) {
		uint8_t expected = 0;
		if (g_btf_layout_state.compare_exchange_strong(
			    expected, 1, std::memory_order_acq_rel,
			    std::memory_order_acquire)) {
			g_btf_layout_in_resolve = true;
			g_btf_layout = resolve_btf_layout(host_btf_path);
			g_btf_layout_in_resolve = false;
			g_btf_layout_state.store(2,
						 std::memory_order_release);
			return g_btf_layout;
		}
		// Lost the race: another thread now owns the resolution.
		state = g_btf_layout_state.load(std::memory_order_acquire);
	}
	// A different thread is publishing the single process-wide layout while
	// state == 1. Wait for its ready release so every thread observes the
	// identical offsets instead of a transient synthetic offset that a BTF
	// consumer, a CO-RE relocation, or the system_analysis instruction could
	// bake in and then disagree with later steady-state task writes. This is
	// the cold one-time path; after publication the state == 2 check at the
	// top returns without yielding, so the hot path takes no extra syscall.
	while (state != 2) {
		sched_yield();
		state = g_btf_layout_state.load(std::memory_order_acquire);
	}
	return g_btf_layout;
}
#endif
} // namespace bpftime
