/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_attach_ctx.hpp"
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include "base_attach_impl.hpp"
#include "handler/map_handler.hpp"
#include "linux/bpf.h"
#include <algorithm>
#include <pthread.h>
#include <time.h>
#if __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
constexpr auto steady_id = CLOCK_MONOTONIC_RAW, coarse_id = CLOCK_MONOTONIC;
#elif __linux__
#include <dlfcn.h>
#include <sys/syscall.h>
constexpr auto steady_id = CLOCK_MONOTONIC, coarse_id = CLOCK_MONOTONIC_COARSE;
#endif
#include "bpftime_helper_group.hpp"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>

#include "platform_utils.hpp"
#include "bpftime_logger.hpp"
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <sys/stat.h>
#include "bpftime_shm.hpp"
#include "bpftime_internal.h"
#include <vector>
#include <utility>
#include <bpftime_shm_internal.hpp>
#include "bpftime_runtime_rs.h"

namespace bpftime
{
alignas(std::atomic_ref<uint32_t>::required_alignment)
uint32_t probe_read_window_config_snapshot;
static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);
void bpftime_set_probe_read_window_config(const runtime_config &config) noexcept
{
	const auto bytes = std::min(config.probe_read_window_bytes, 512u);
	const auto pre = std::min(config.probe_read_lookbehind_bytes, bytes);
	std::atomic_ref(probe_read_window_config_snapshot)
		.store((bytes + 1) | (pre << 13), std::memory_order_relaxed);
}

thread_local const perf_sample_override *current_perf_sample_override = nullptr;

// Native TLS storage and access to C++ SHM objects.
static auto *async_ring() noexcept
{
	return shm_holder.global_shared_memory.get_async_tail_call_ring();
}
extern "C" {
void *bpftime_host_tls() noexcept
{
	alignas(16) static thread_local unsigned char storage[80];
	return storage;
}
int bpftime_host_vcpu_slot_count() noexcept
{
	return bpftime_global_shm_is_initialized() ?
		       shm_holder.global_shared_memory.vcpu_slot_count() :
		       0;
}
int bpftime_host_try_lease_vcpu(int cpu) noexcept
{
	return shm_holder.global_shared_memory.try_lease_vcpu(cpu);
}
void bpftime_host_release_vcpu(int cpu) noexcept
{
	shm_holder.global_shared_memory.release_vcpu(cpu);
}
AsyncSlots bpftime_host_slots() noexcept
{
	auto *r = async_ring();
	if (!r)
		return {};
	auto &s = r->slots[0];
	return { &s.lock,	   &s.ready,  &s.executing, &r->prod_seed,
		 &r->dead_skipped, sizeof(s), r->capacity,  int(r->real_ncpu) };
}
void bpftime_host_ring_unlock(int slot) noexcept
{
	if (auto *r = async_ring())
		r->unlock_slot(slot);
}
uint64_t bpftime_host_generation() noexcept
{
	if (current_perf_sample_override ||
	    !bpftime_global_shm_is_initialized())
		return 0;
	auto *r = async_ring();
	return r ? r->prog_array_gen.load(std::memory_order_acquire) : 0;
}
const AsyncRule *bpftime_host_rules(uint32_t *n) noexcept
{
	auto *r = async_ring();
	if (!r)
		return nullptr;
	*n = r->rule_count;
	return r->rules;
}
void bpftime_host_log(const char *name, int64_t pc, int imm,
		      bool rejected) noexcept
{
	if (rejected)
		BPFTIME_LOG_ERROR("Program {} rejected at PC {} (imm {})", name, pc,
			     imm);
	else if (pc < 0)
		BPFTIME_LOG_WARN("JIT failed or unsafe, using interpreter");
	else
		BPFTIME_LOG_WARN(
			"Program {} rewrites a CO-RE poison call to exit at PC {}. r0 may be unspecified",
			name, pc);
}
}

static thread_local std::unordered_map<int, std::unique_ptr<bpftime_prog>>
	*test_run_cache;

scoped_test_run_prog_cache::scoped_test_run_prog_cache()
	: prev(std::exchange(test_run_cache, &progs))
{
}

scoped_test_run_prog_cache::~scoped_test_run_prog_cache()
{
	test_run_cache = prev;
}

} // namespace bpftime

// Helpers are noexcept, so they reach the attach context through this weak
// boundary: a process without an agent or syscall server links only this
// fallback, and the helper sees nullptr instead.
std::atomic<bpftime::bpf_attach_ctx *> bpftime_preload_ctx{};
bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept;
__attribute__((weak)) bpftime::bpf_attach_ctx *
try_get_global_attach_ctx() noexcept
{
	return bpftime_preload_ctx.load(std::memory_order_acquire);
}

extern "C" {

uint64_t bpftime_seq_write(uint64_t, uint64_t, uint64_t) noexcept
{
	return -EOPNOTSUPP;
}

#if __linux__
#ifdef ENABLE_PROBE_READ_CHECK
// Static initial-exec TLS must fit glibc's late-dlopen surplus. The
// snapshot is capped at 512 bytes (DECISIONS.md 2026-11-27).
static thread_local ProbeWindow probe_window{};
#endif
#if defined(__x86_64__) || defined(__aarch64__)
static thread_local void *task_base;
static thread_local size_t task_size;
#endif
#elif __APPLE__
int64_t bpftime_host_mach_copy(uint64_t dst, uint64_t src, size_t size) noexcept
{
	mach_vm_size_t copied = 0;
	auto rc = mach_vm_read_overwrite(mach_task_self(), src, size, dst, &copied);
	return rc == KERN_SUCCESS && copied == size ? 0 : -EFAULT;
}
#endif

int64_t bpftime_host_probe_read(uint64_t dst, int64_t size, uint64_t src,
				[[maybe_unused]] bool task) noexcept
{
	if (!size)
		return 0;
	if (unlikely(size < 0 || !dst || !src))
		return -EFAULT;
#if __linux__
	if (const auto *ov = bpftime::current_perf_sample_override; unlikely(ov)) {
#if defined(__x86_64__) || defined(__aarch64__)
		auto base = (uintptr_t)task_base;
		auto len = task_size;
		if (task && base && src >= base && (size_t)size <= len &&
		    src - base <= len - size) {
			memcpy((void *)dst, (const void *)src, size);
			return 0;
		}
#endif
		if (ov->pid > 0) {
			if (ov->stack_data && src >= ov->stack_rsp &&
			    (size_t)size <= ov->stack_len &&
			    src - ov->stack_rsp <= ov->stack_len - size) {
				auto offset = src - ov->stack_rsp;
				memcpy((void *)dst, ov->stack_data + offset, size);
				return 0;
			}
			return bpftime_rs_probe_copy(ov->pid, dst, src, size, false);
		}
	}
#endif
#ifndef ENABLE_PROBE_READ_CHECK
	memcpy((void *)dst, (const void *)src, size);
	return 0;
#elif __linux__
	using namespace bpftime::attach;
	if (current_thread_attach_callback_depth) {
		auto config = std::atomic_ref(bpftime::probe_read_window_config_snapshot);
		return bpftime_rs_probe_window(
			&probe_window, current_thread_attach_event_generation,
			config.load(std::memory_order_relaxed), dst, src, size);
	}
#endif
	return bpftime_rs_probe_copy(0, dst, src, size, false);
}

int64_t bpftime_probe_read(uint64_t dst, int64_t size, uint64_t src, uint64_t,
			   uint64_t) noexcept
{
	return bpftime_host_probe_read(dst, size, src, true);
}

int64_t bpftime_probe_write_user(uint64_t dst, uint64_t src, int64_t len,
				 uint64_t, uint64_t) noexcept
{
	if (unlikely(bpftime::current_perf_sample_override))
		return -EPERM;
	if (unlikely(len < 0))
		return -EFAULT;
#if defined(ENABLE_PROBE_READ_CHECK) && __linux__
	// Invalidate even when the write itself uses benchmark-only memcpy.
	probe_window.generation = probe_window.len = 0;
#endif
	if (!len)
		return 0;
	if (!dst || !src)
		return -EFAULT;
#ifndef ENABLE_PROBE_WRITE_CHECK
	memcpy((void *)dst, (const void *)src, len);
	return 0;
#else
	return bpftime_rs_probe_copy(0, dst, src, len, true);
#endif
}

// Initial-exec TLS on Linux. Never seed or advance the host's rand().
static thread_local uint64_t prng_state;
static std::atomic<const char *> comm_name;

uint64_t bpftime_get_prandom_u32() noexcept
{
	return bpftime_rs_prandom_u32(&prng_state);
}

uint64_t bpftime_ktime_get_ns(uint64_t, uint64_t, uint64_t, uint64_t,
			      uint64_t) noexcept
{
	auto *ov = bpftime::current_perf_sample_override;
	return ov && ov->ktime_ns ? ov->ktime_ns : bpftime_rs_clock(steady_id);
}

uint64_t bpf_ktime_get_coarse_ns(uint64_t, uint64_t, uint64_t, uint64_t,
				 uint64_t) noexcept
{
	auto *ov = bpftime::current_perf_sample_override;
	return ov && ov->ktime_ns ? ov->ktime_ns : bpftime_rs_clock(coarse_id);
}

// bpf_ktime_get_tai_ns (208): the kernel reads CLOCK_TAI. Linux's vDSO serves
// CLOCK_TAI, so the call stays in userspace; CLOCK_REALTIME stands in on
// systems without CLOCK_TAI (TAI differs from it only by a constant offset).
uint64_t bpftime_ktime_get_tai_ns(uint64_t, uint64_t, uint64_t, uint64_t,
				  uint64_t) noexcept
{
	timespec spec{};
#ifdef CLOCK_TAI
	clock_gettime(CLOCK_TAI, &spec);
#else
	clock_gettime(CLOCK_REALTIME, &spec);
#endif
	return spec.tv_sec * (uint64_t)1000000000 + spec.tv_nsec;
}

// Cache the calling thread's local and procfs-translated identities. A child
// must discard both, even if it was forked by a non-leader thread.
static thread_local uint64_t local_identity, host_identity;
#if __linux__
static thread_local struct {
	StackBounds range;
	bool failed;
} async_stack;
#endif
pid_t bpftime_cached_tgid = getpid();
extern const int bpftime_identity_atfork_status = pthread_atfork(
	nullptr, nullptr, [] {
		bpftime_cached_tgid = getpid();
		comm_name.store(nullptr, std::memory_order_relaxed);
		local_identity = host_identity = prng_state = 0;
#if __linux__
		bpftime_rs_reset_identity();
		async_stack = {};
#ifdef ENABLE_PROBE_READ_CHECK
		probe_window.generation = probe_window.len = 0;
#endif
#endif
	});

#if __linux__
// Keep platform stat layouts out of the generated ABI. Only the PID
// namespace needs the device number, and cgroup paths must be directories.
uint64_t bpftime_host_inode(const char *path, uint64_t *dev) noexcept
{
	struct stat st {};
	const int host_error = errno;
	const int rc = stat(path, &st);
	errno = host_error;
	if (rc || (!dev && !S_ISDIR(st.st_mode)))
		return 0;
	if (dev)
		*dev = st.st_dev;
	return st.st_ino;
}
#endif

// Async slots need local IDs only. Never cache if the fork handler failed.
uint64_t bpftime_host_local_identity() noexcept
{
	if (local_identity)
		return local_identity;
#if __linux__
	uint32_t tid = syscall(SYS_gettid);
#else
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
#endif
	const bool cache = bpftime_identity_atfork_status == 0;
	const uint64_t id = (uint64_t(cache ? bpftime_cached_tgid : getpid()) << 32) | tid;
	if (cache)
		local_identity = id;
	return id;
}

uint64_t bpftime_get_current_pid_tgid(uint64_t, uint64_t, uint64_t, uint64_t,
				      uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov && ov->pid > 0)
		return (uint64_t(uint32_t(ov->pid)) << 32) | uint32_t(ov->tid);
	if (host_identity)
		return host_identity;
	auto id = bpftime_host_local_identity();
#if __linux__
	const auto &config = bpftime::get_agent_bootstrap_config();
	if (config.host_procfs[0])
		id = bpftime_rs_host_identity(&config, id);
#endif
	if (!bpftime_identity_atfork_status)
		host_identity = id;
	return id;
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
// The weak attach resolver leaves the 64 KiB fallback on hosts without BTF.
static const auto &task_layout()
{
	static const auto result = [] {
		struct {
			unsigned long size = 64 * 1024;
			long tp = -1, pid = -1, tgid = -1;
		} t;
		bpftime::bpftime_resolve_kernel_task_layout(&t.size, &t.tp,
							    &t.pid, &t.tgid);
		return t;
	}();
	return result;
}

long bpftime_get_current_task_tpbase_offset() noexcept
{
	auto tp = task_layout().tp;
#if defined(__x86_64__)
	return tp < 0 ? 0x14d0 : tp;
#else
	return tp < 0 ? 0x8c0 : tp;
#endif
}

// Only the pointer and extent fit in late-dlopen static TLS. The pthread
// key owns the aligned task until thread exit, including across fork.
static bool init_task(size_t size)
{
	static pthread_key_t key;
	static const int err = pthread_key_create(&key, [](void *p) {
		task_base = nullptr;
		free(p);
	});
	void *p = nullptr;
	if (err || size < 8 || posix_memalign(&p, 64, size))
		return false;
	if (pthread_setspecific(key, p)) {
		free(p);
		return false;
	}
	task_size = size;
	task_base = memset(p, 0, size);
	return true;
}
#endif

uint64_t bpftime_get_current_task(uint64_t, uint64_t, uint64_t, uint64_t,
				  uint64_t) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	const auto &t = task_layout();
	if (!task_base && !init_task(t.size))
		return 0;
	static const auto offset = [&] {
		const auto &c = bpftime::get_agent_bootstrap_config();
		auto off = c.system_analysis_tpbase_offset;
		if (c.has_system_analysis_tpbase_offset && off <= t.size - 8)
			return off;
		return uint64_t(bpftime_get_current_task_tpbase_offset());
	}();
	auto put = [&](size_t pos, auto value) {
		if (pos <= t.size - sizeof(value))
			memcpy(static_cast<char *>(task_base) + pos, &value,
			       sizeof(value));
	};
	// Refresh helper 14's identity after fork, and use the sampled
	// thread.fsbase or thread.uw.tp_value during profiler replay.
	if (t.pid >= 0 || t.tgid >= 0) {
		auto id = bpftime_get_current_pid_tgid(0, 0, 0, 0, 0);
		put(t.pid, uint32_t(id));
		put(t.tgid, uint32_t(id >> 32));
	}
	const auto *ov = bpftime::current_perf_sample_override;
	put(offset, ov ? ov->fsbase : uintptr_t(__builtin_thread_pointer()));
	return uintptr_t(task_base);
#else
	return 0;
#endif
}

// Keep the executable name in BSS even on the first allocator callback.
// No heap, TLS buffer or atexit destructor. The winner publishes the name
// once per image. comm_path itself marks publication in progress. Concurrent
// callers resolve privately without waiting. This is not a SIGTRAP helper.
static char comm_path[PATH_MAX + 1];

static uint64_t copy_comm(uint64_t buf, size_t size, const char *name)
{
	if (!buf)
		return -EFAULT;
	if (!size)
		return -EINVAL;
	if (!name) {
		memset((void *)buf, 0, size);
		return -ENOENT;
	}
	strncpy((char *)buf, name, size)[size - 1] = 0;
	return 0;
}

static __attribute__((noinline)) uint64_t comm_fallback(uint64_t buf,
							size_t size)
{
	char comm[32]{};
	return copy_comm(buf, size,
			 bpftime_rs_read_task_comm(comm, sizeof(comm)));
}

uint64_t bpftime_get_current_comm(uint64_t buf, uint64_t size, uint64_t,
				  uint64_t, uint64_t) noexcept
{
	auto *ov = bpftime::current_perf_sample_override;
	if (ov && ov->comm)
		return copy_comm(buf, size, ov->comm);
	const char *name = comm_name.load(std::memory_order_acquire);
	if (!name && comm_name.compare_exchange_strong(name, comm_path)) {
		name = bpftime_rs_read_comm(comm_path, sizeof(comm_path));
		comm_name.store(name, std::memory_order_release);
	}
	if (name == comm_path)
		return comm_fallback(buf, size);
	return copy_comm(buf, size, name);
}

int64_t bpf_probe_read_str(uint64_t buf, uint64_t bufsz, uint64_t ptr, uint64_t,
			   uint64_t) noexcept
{
	if (!bufsz)
		return 0;
#ifdef ENABLE_PROBE_READ_CHECK
	constexpr bool checked = true;
	static const size_t page = [] {
		long n = sysconf(_SC_PAGESIZE);
		return n > 0 ? size_t(n) : 4096;
	}();
#else
#if __linux__
	auto *ov = bpftime::current_perf_sample_override;
	if (!ov || ov->pid <= 0)
#endif
		return bpftime_rs_probe_read_str((void *)buf, bufsz, (const void *)ptr);
	constexpr size_t page = 4096;
	constexpr bool checked = false;
#endif
	bool exact = !bpftime::current_perf_sample_override &&
		     !bpftime::attach::current_thread_attach_callback_depth;
	return bpftime_rs_probe_string(buf, bufsz, ptr, page, exact, checked);
}

using bpf_helper5_fn = uint64_t(uint64_t, uint64_t, uint64_t, uint64_t,
				uint64_t) noexcept;
bpf_helper5_fn bpftime_map_lookup_elem_helper, bpftime_map_update_elem_helper,
	bpftime_map_delete_elem_helper, bpftime_map_push_elem_helper,
	bpftime_map_pop_elem_helper, bpftime_map_peek_elem_helper,
	bpftime_map_lookup_percpu_elem_helper, bpf_perf_event_output;

bool bpftime_host_bounds(void *, uint64_t addr, uint64_t size) noexcept
{
	return bpftime::shm_holder.global_shared_memory.is_within_shm_segment(
		addr, size);
}

static thread_local uint32_t current_tail_call_depth;

scoped_async_tail_call_depth::scoped_async_tail_call_depth(
	uint32_t depth) noexcept
	: prev_depth(std::exchange(current_tail_call_depth, depth))
{
}

scoped_async_tail_call_depth::~scoped_async_tail_call_depth() noexcept
{
	current_tail_call_depth = prev_depth;
}

} // extern "C"

namespace bpftime
{
static bool offload_tail(bpftime_prog *prog, int idx, void *ctx,
			 size_t size) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	auto *ring = async_ring();
	if (!ring || current_perf_sample_override)
		return false;
	auto af = prog->get_async_flags(
		ring->prog_array_gen.load(std::memory_order_acquire));
	if (!(af & ASYNC_FLAG_CHAIN_OK))
		return false;
	return bpftime_rs_trigger(prog->prog_name(), idx) &&
	       bpftime_host_offload(prog, ctx, size, current_tail_call_depth,
				    af);
#else
	return false;
#endif
}

bool bpftime_host_offload(const bpftime_prog *prog, const void *ctx,
			  size_t size, uint8_t depth, uint8_t af) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	auto *ring = async_ring();
	static __thread bool in_push __attribute__((tls_model("initial-exec")));
	if (!ring || in_push || current_perf_sample_override || !prog ||
	    !(af & ASYNC_FLAG_CHAIN_OK) || prog->get_prog_fd() < 0 ||
	    size > ring->MAX_CTX_BYTES)
		return false;
	in_push = true;
	const int i = bpftime_claim_or_get_async_slot();
	if (i < 0 || ring->slots[i].ready.load(std::memory_order_relaxed)) {
		ring->sync_fallbacks.fetch_add(1, std::memory_order_relaxed);
		in_push = false;
		return false;
	}
	auto &slot = ring->slots[i];
	if (ctx && size)
		memcpy(slot.ctx_buf, ctx, size);
	slot.ctx_len = size;
	slot.target_prog_fd = prog->get_prog_fd();
	const auto id = bpftime_host_local_identity();
	slot.pid = id >> 32;
	slot.tid = id;
	slot.tail_call_depth = depth;
	slot.ktime_ns = bpftime_ktime_get_ns(0, 0, 0, 0, 0);
	slot.comm[0] = 0;
	bpftime_get_current_comm(uintptr_t(slot.comm), sizeof(slot.comm), 0, 0,
				 0);
	auto cookie = bpf_attach_ctx::current_cookie();
	slot.has_cookie = cookie.has_value();
	slot.attach_cookie = cookie.value_or(0);
	slot.func_ip = attach::current_thread_attach_func_ip;
	slot.fsbase = uintptr_t(__builtin_thread_pointer());
#if defined(__x86_64__)
	constexpr size_t sp_off = 19 * 8;
#else
	constexpr size_t sp_off = 31 * 8;
#endif
	slot.stack_rsp = slot.stack_len = 0;
	if ((af & ASYNC_FLAG_STACK_SNAP) && ring->max_stack_bytes &&
	    size >= sp_off + 8) {
		memcpy(&slot.stack_rsp, slot.ctx_buf + sp_off, 8);
		const auto sp = slot.stack_rsp;
		if (bpftime_identity_atfork_status)
			async_stack = {};
		auto &[range, failed] = async_stack;
		auto top = sp >= range.lo && sp < range.hi ? range.hi : 0;
		if (sp && !top && !failed) {
			auto bounds = bpftime_rs_stack_bounds(sp, slot.fsbase);
			top = bounds.hi;
			failed = !top;
			if (top)
				range = bounds;
		}
		if (top) {
			slot.stack_len = std::min<uint64_t>(
				top - sp, ring->max_stack_bytes);
			memcpy(ring->stack_buf(i), (const void *)sp,
			       slot.stack_len);
		}
	}
	slot.executing = 0;
	slot.ready.store(1, std::memory_order_release);
	ring->enqueued.fetch_add(1, std::memory_order_relaxed);
	in_push = false;
	return true;
#else
	return false;
#endif
}
} // namespace bpftime

extern "C" {
using namespace bpftime;

uint64_t bpftime_tail_call(uint64_t ctx, uint64_t array,
			   uint64_t index) noexcept
{
	auto *m = shm_holder.global_shared_memory.get_manager();
	if (!m)
		return -1;
	auto *map = std::get_if<bpf_map_handler>(&m->get_handler(int(array)));
	int idx = index;
	if (!map || !map->try_get_prog_array_impl())
		return -1;
	auto *target =
		static_cast<const int *>(map->map_lookup_elem(&idx, true));
	if (!target)
		return -1;
	int fd = *target;
	auto *handler = std::get_if<bpf_prog_handler>(&m->get_handler(fd));
	// Collector continuations allow 128 hops, foreground threads 32.
	const auto depth = current_tail_call_depth;
	if (handler && depth >= (current_perf_sample_override ? 128u : 32u)) {
		BPFTIME_LOG_ERROR("tail call depth limit exceeded");
		return -1;
	}
	char scratch[64];
	auto size = bpftime_rs_tail_context(ctx, handler != nullptr);
	void *next = reinterpret_cast<void *>(ctx);
	if (size <= sizeof(scratch)) {
		if (size)
			memcpy(scratch, next, size);
		memset(scratch + size, 0, sizeof(scratch) - size);
		next = scratch;
		size = sizeof(scratch);
	}

	uint64_t ret = 0;
	if (!handler) {
#if __linux__
		// The weak test-run fallback returns -ENOTSUP without libbpf.
		unsigned long result = 0;
		auto err = bpftime_kernel_prog_test_run(
			fd, scratch, sizeof(scratch), &result);
		close(fd);
		if (err < 0) {
			BPFTIME_LOG_ERROR("Failed to run kernel program: {}", err);
			return -1;
		}
		ret = result;
#else
		return -ENOTSUP;
#endif
	} else {
		scoped_async_tail_call_depth guard(depth + 1);
		bpftime_prog *prog = nullptr;
		auto *cache = test_run_cache;
		if (unlikely(cache)) {
			if (auto it = cache->find(fd); it != cache->end())
				prog = it->second.get();
		} else if (auto *attach = ::try_get_global_attach_ctx()) {
			prog = attach->find_instantiated_prog(fd);
		}
		std::unique_ptr<bpftime_prog> fallback;
		if (!prog) {
			fallback = std::make_unique<bpftime_prog>(
				handler->insns.data(), handler->insns.size(),
				handler->name);
			prog = fallback.get();
			prog->set_prog_fd(fd);
			if (load_prog_and_helpers(
				    prog, bpftime_get_runtime_config()) < 0)
				return -1;
			if (cache)
				cache->emplace(fd, std::move(fallback));
		}
		if (!offload_tail(prog, idx, next, size) &&
		    prog->bpftime_prog_exec(next, size, &ret) < 0)
			return -1;
	}
	bpftime_rs_tail_return(ret);
	return 0;
}

uint64_t bpftime_get_attach_cookie(uint64_t, uint64_t, uint64_t, uint64_t,
				   uint64_t) noexcept
{
	if (auto *ctx = bpftime::attach::current_signal_callback)
		return ctx->cookie.value_or(0);
	if (auto *ov = current_perf_sample_override; ov && ov->has_cookie)
		return ov->attach_cookie;
	return bpf_attach_ctx::current_cookie().value_or(0);
}

uint64_t bpftime_get_func_ip(uint64_t, uint64_t, uint64_t, uint64_t,
			     uint64_t) noexcept
{
	if (auto *ctx = bpftime::attach::current_signal_callback)
		return ctx->function_ip;
	auto *ov = current_perf_sample_override;
	return ov && ov->func_ip ? ov->func_ip :
				   attach::current_thread_attach_func_ip;
}

#define ETH_HLEN 14 /* Total octets in header.	 */

/* Userspace XDP context for the userspace XDP example. The canonical layout
 * lives in example/xdp-counter/userspace_xdp.h; keep these fields identical. */
struct xdp_md_userspace {
	uint64_t data;
	uint64_t data_end;
	uint32_t data_meta;
	uint32_t ingress_ifindex;
	uint32_t rx_queue_index;
	uint32_t egress_ifindex;
	// additional fields
	uint64_t buffer_start; // record the start of the available buffer
	uint64_t buffer_end; // record the end of the available buffer
};

long bpftime_xdp_adjust_head(struct xdp_md_userspace *xdp, int offset) noexcept
{
	// We don't use xdp meta data
	uint64_t data = xdp->data + offset;
	if (unlikely(data > xdp->data_end - ETH_HLEN) || data > xdp->buffer_end)
		return -EINVAL;
	if (data < xdp->buffer_start) {
		// The requested head is before the buffer, so the head can only
		// move as far as buffer_start. Move the packet there so that the
		// bytes xdp->data is about to point at are the packet, and so the
		// move stays inside [buffer_start, buffer_end): the old form
		// computed the destination as
		// buffer_start + (buffer_start - data), which both lands past the
		// requested head and can run beyond buffer_end.
		uint64_t len = xdp->data_end - xdp->data;
		if (len > xdp->buffer_end - xdp->buffer_start)
			return -EINVAL;
		memmove(reinterpret_cast<void *>(xdp->buffer_start),
			reinterpret_cast<void *>(xdp->data), len);
		data = xdp->buffer_start;
	}
	xdp->data = data;
	return 0;
}

long bpftime_xdp_adjust_tail(struct xdp_md_userspace *xdp_md,
			     int delta) noexcept
{
	// We don't use xdp meta data
	uint64_t data = xdp_md->data_end + delta;
	if (data < xdp_md->data || data < xdp_md->buffer_start ||
	    data > xdp_md->buffer_end) {
		return -EINVAL;
	}
	if (delta > 0)
		memset(reinterpret_cast<void *>(xdp_md->data_end), 0, delta);
	xdp_md->data_end = data;
	return 0;
}

} // extern "C"

int bpf_attach_ctx::generate_stack(attach::stack_walk_data &walk) noexcept
{
	auto *link = current_link();
	auto *source = link ? link->backend : nullptr;
	if (!source || !source->ops.generate_stack) {
		auto *ctx = ::try_get_global_attach_ctx();
		source = ctx ? ctx->backend_for(static_cast<int>(
				       bpf_event_type::BPF_TYPE_UPROBE)) :
			       nullptr;
	}
	if (!source)
		return -ENOTSUP;
	if (source->ops.generate_stack) {
		int count = source->ops.generate_stack(
			source->self, walk.frames, walk.max_frames);
		if (count < 0)
			return count;
		walk.count = count;
	} else if (source->impl) {
		if (!source->impl->call_attach_specific_function(
			    "generate_stack", &walk))
			walk.count = 0;
	} else {
		return -ENOTSUP;
	}
	return walk.count > walk.max_frames ? -EFAULT : 0;
}

extern "C" {

// A synthetic tracepoint or syscall context may have no frames. Both helpers
// accept an empty walk without heap allocation inside the host callback.
int64_t bpftime_get_stackid(uint64_t, uint64_t map_raw, uint64_t flags,
			    uint64_t, uint64_t) noexcept
{
	if (!(flags & BPF_F_USER_STACK))
		return -ENOTSUP;
	attach::stack_walk_data walk;
	if (int err = bpf_attach_ctx::generate_stack(walk); err < 0)
		return err;
	const size_t skip = std::min<size_t>(flags & BPF_F_SKIP_FIELD_MASK, walk.count);
	int real_map_fd = (int)map_raw;
	if (!shm_holder.global_shared_memory.is_map_fd(real_map_fd))
		return -EINVAL;
	auto *map = std::get_if<bpf_map_handler>(
		&shm_holder.global_shared_memory.get_handler(real_map_fd));
	if (!map || map->type != bpftime::bpf_map_type::BPF_MAP_TYPE_STACK_TRACE ||
	    !map->has_map_impl())
		return -EINVAL;
	auto *impl = static_cast<stack_trace_map_data *>(map->get_map_impl_raw());
	auto h = impl->view();
	// Preserve negative errors such as -EEXIST on a collision.
	return bpftime_rs_stacktrace_fill(&h, walk.frames + skip, walk.count - skip,
					  (flags & BPF_F_REUSE_STACKID) != 0,
					  (flags & BPF_F_FAST_STACK_CMP) != 0);
}

int64_t bpftime_get_stack(uint64_t, uint64_t buf, uint64_t size,
			  uint64_t flags, uint64_t) noexcept
{
	if (!(flags & BPF_F_USER_STACK) || (flags & BPF_F_USER_BUILD_ID))
		return -ENOTSUP;
	auto *dst = reinterpret_cast<char *>(buf);
	if (size && !dst)
		return -EFAULT;
	if (size % sizeof(uint64_t)) {
		memset(dst, 0, size);
		return -EINVAL;
	}
	attach::stack_walk_data walk;
	if (int err = bpf_attach_ctx::generate_stack(walk); err < 0)
		return err;
	const size_t skip = flags & BPF_F_SKIP_FIELD_MASK;
	const bool invalid = walk.count && skip > walk.count;
	const size_t copied = skip < walk.count ?
		std::min<size_t>(size, (walk.count - skip) * sizeof(uint64_t)) : 0;
	if (copied)
		memcpy(dst, walk.frames + skip, copied);
	if (size > copied)
		memset(dst + copied, 0, size - copied);
	return invalid ? -EFAULT : static_cast<int64_t>(copied);
}

} // extern "C"

namespace bpftime
{

int bpftime_prog::bpftime_prog_exec(void *ctx, size_t len, uint64_t *out) const
{
	return exec_with_link(ctx, len, out, nullptr);
}

int bpftime_prog::exec_with_link(void *ctx, size_t len, uint64_t *out,
				 const void *link) const noexcept
{
	return bpftime_rs_exec(&state, ctx, len, out,
			       attach::current_signal_callback, link);
}

int bpftime_prog::bpftime_prog_register_raw_helper(bpftime_helper_info h)
{
	return bpftime_rs_register(&state, h.index, h.name, h.fn);
}

extern "C" bool helper_is_async_signal_safe(unsigned index, void *fn)
{
	if ((index == 173 && fn == (void *)bpftime_get_func_ip) ||
	    (index == 174 && fn == (void *)bpftime_get_attach_cookie) ||
	    (index == 58 && fn == (void *)bpftime_override_return) ||
	    (index == 187 && fn == (void *)bpftime_set_retval))
		return true;
	// Trap-uprobe signal-context helpers use fixed UAPI ids 183/184/186.
	// The frida backend registers its own, not signal-safe, functions at the
	// same ids, so this id-only check relies on the agent registering one
	// uprobe backend per context (trap or frida, never both).
	if (index == 183 || index == 184 || index == 186)
		return true;
	return false;
}

// copied from kernel/include/uapi/linux/bpf.h
// Maintainer decision (see DECISIONS.md, #1238 / #1244 / #1404): DO NOT delete or trim entries
// from this table; keep the complete Linux UAPI bpf_func_id enum intact.
// Rationale: helper IDs stay aligned with upstream UAPI across Linux and Darwin builds.
enum bpf_func_id {
	BPF_FUNC_unspec = 0,
	BPF_FUNC_map_lookup_elem = 1,
	BPF_FUNC_map_update_elem = 2,
	BPF_FUNC_map_delete_elem = 3,
	BPF_FUNC_probe_read = 4,
	BPF_FUNC_ktime_get_ns = 5,
	BPF_FUNC_trace_printk = 6,
	BPF_FUNC_get_prandom_u32 = 7,
	BPF_FUNC_get_smp_processor_id = 8,
	BPF_FUNC_skb_store_bytes = 9,
	BPF_FUNC_l3_csum_replace = 10,
	BPF_FUNC_l4_csum_replace = 11,
	BPF_FUNC_tail_call = 12,
	BPF_FUNC_clone_redirect = 13,
	BPF_FUNC_get_current_pid_tgid = 14,
	BPF_FUNC_get_current_uid_gid = 15,
	BPF_FUNC_get_current_comm = 16,
	BPF_FUNC_get_cgroup_classid = 17,
	BPF_FUNC_skb_vlan_push = 18,
	BPF_FUNC_skb_vlan_pop = 19,
	BPF_FUNC_skb_get_tunnel_key = 20,
	BPF_FUNC_skb_set_tunnel_key = 21,
	BPF_FUNC_perf_event_read = 22,
	BPF_FUNC_redirect = 23,
	BPF_FUNC_get_route_realm = 24,
	BPF_FUNC_perf_event_output = 25,
	BPF_FUNC_skb_load_bytes = 26,
	BPF_FUNC_get_stackid = 27,
	BPF_FUNC_csum_diff = 28,
	BPF_FUNC_skb_get_tunnel_opt = 29,
	BPF_FUNC_skb_set_tunnel_opt = 30,
	BPF_FUNC_skb_change_proto = 31,
	BPF_FUNC_skb_change_type = 32,
	BPF_FUNC_skb_under_cgroup = 33,
	BPF_FUNC_get_hash_recalc = 34,
	BPF_FUNC_get_current_task = 35,
	BPF_FUNC_probe_write_user = 36,
	BPF_FUNC_current_task_under_cgroup = 37,
	BPF_FUNC_skb_change_tail = 38,
	BPF_FUNC_skb_pull_data = 39,
	BPF_FUNC_csum_update = 40,
	BPF_FUNC_set_hash_invalid = 41,
	BPF_FUNC_get_numa_node_id = 42,
	BPF_FUNC_skb_change_head = 43,
	BPF_FUNC_xdp_adjust_head = 44,
	BPF_FUNC_probe_read_str = 45,
	BPF_FUNC_get_socket_cookie = 46,
	BPF_FUNC_get_socket_uid = 47,
	BPF_FUNC_set_hash = 48,
	BPF_FUNC_setsockopt = 49,
	BPF_FUNC_skb_adjust_room = 50,
	BPF_FUNC_redirect_map = 51,
	BPF_FUNC_sk_redirect_map = 52,
	BPF_FUNC_sock_map_update = 53,
	BPF_FUNC_xdp_adjust_meta = 54,
	BPF_FUNC_perf_event_read_value = 55,
	BPF_FUNC_perf_prog_read_value = 56,
	BPF_FUNC_getsockopt = 57,
	BPF_FUNC_override_return = 58,
	BPF_FUNC_sock_ops_cb_flags_set = 59,
	BPF_FUNC_msg_redirect_map = 60,
	BPF_FUNC_msg_apply_bytes = 61,
	BPF_FUNC_msg_cork_bytes = 62,
	BPF_FUNC_msg_pull_data = 63,
	BPF_FUNC_bind = 64,
	BPF_FUNC_xdp_adjust_tail = 65,
	BPF_FUNC_skb_get_xfrm_state = 66,
	BPF_FUNC_get_stack = 67,
	BPF_FUNC_skb_load_bytes_relative = 68,
	BPF_FUNC_fib_lookup = 69,
	BPF_FUNC_sock_hash_update = 70,
	BPF_FUNC_msg_redirect_hash = 71,
	BPF_FUNC_sk_redirect_hash = 72,
	BPF_FUNC_lwt_push_encap = 73,
	BPF_FUNC_lwt_seg6_store_bytes = 74,
	BPF_FUNC_lwt_seg6_adjust_srh = 75,
	BPF_FUNC_lwt_seg6_action = 76,
	BPF_FUNC_rc_repeat = 77,
	BPF_FUNC_rc_keydown = 78,
	BPF_FUNC_skb_cgroup_id = 79,
	BPF_FUNC_get_current_cgroup_id = 80,
	BPF_FUNC_get_local_storage = 81,
	BPF_FUNC_sk_select_reuseport = 82,
	BPF_FUNC_skb_ancestor_cgroup_id = 83,
	BPF_FUNC_sk_lookup_tcp = 84,
	BPF_FUNC_sk_lookup_udp = 85,
	BPF_FUNC_sk_release = 86,
	BPF_FUNC_map_push_elem = 87,
	BPF_FUNC_map_pop_elem = 88,
	BPF_FUNC_map_peek_elem = 89,
	BPF_FUNC_msg_push_data = 90,
	BPF_FUNC_msg_pop_data = 91,
	BPF_FUNC_rc_pointer_rel = 92,
	BPF_FUNC_spin_lock = 93,
	BPF_FUNC_spin_unlock = 94,
	BPF_FUNC_sk_fullsock = 95,
	BPF_FUNC_tcp_sock = 96,
	BPF_FUNC_skb_ecn_set_ce = 97,
	BPF_FUNC_get_listener_sock = 98,
	BPF_FUNC_skc_lookup_tcp = 99,
	BPF_FUNC_tcp_check_syncookie = 100,
	BPF_FUNC_sysctl_get_name = 101,
	BPF_FUNC_sysctl_get_current_value = 102,
	BPF_FUNC_sysctl_get_new_value = 103,
	BPF_FUNC_sysctl_set_new_value = 104,
	BPF_FUNC_strtol = 105,
	BPF_FUNC_strtoul = 106,
	BPF_FUNC_sk_storage_get = 107,
	BPF_FUNC_sk_storage_delete = 108,
	BPF_FUNC_send_signal = 109,
	BPF_FUNC_tcp_gen_syncookie = 110,
	BPF_FUNC_skb_output = 111,
	BPF_FUNC_probe_read_user = 112,
	BPF_FUNC_probe_read_kernel = 113,
	BPF_FUNC_probe_read_user_str = 114,
	BPF_FUNC_probe_read_kernel_str = 115,
	BPF_FUNC_tcp_send_ack = 116,
	BPF_FUNC_send_signal_thread = 117,
	BPF_FUNC_jiffies64 = 118,
	BPF_FUNC_read_branch_records = 119,
	BPF_FUNC_get_ns_current_pid_tgid = 120,
	BPF_FUNC_xdp_output = 121,
	BPF_FUNC_get_netns_cookie = 122,
	BPF_FUNC_get_current_ancestor_cgroup_id = 123,
	BPF_FUNC_sk_assign = 124,
	BPF_FUNC_ktime_get_boot_ns = 125,
	BPF_FUNC_seq_printf = 126,
	BPF_FUNC_seq_write = 127,
	BPF_FUNC_sk_cgroup_id = 128,
	BPF_FUNC_sk_ancestor_cgroup_id = 129,
	BPF_FUNC_ringbuf_output = 130,
	BPF_FUNC_ringbuf_reserve = 131,
	BPF_FUNC_ringbuf_submit = 132,
	BPF_FUNC_ringbuf_discard = 133,
	BPF_FUNC_ringbuf_query = 134,
	BPF_FUNC_csum_level = 135,
	BPF_FUNC_skc_to_tcp6_sock = 136,
	BPF_FUNC_skc_to_tcp_sock = 137,
	BPF_FUNC_skc_to_tcp_timewait_sock = 138,
	BPF_FUNC_skc_to_tcp_request_sock = 139,
	BPF_FUNC_skc_to_udp6_sock = 140,
	BPF_FUNC_get_task_stack = 141,
	BPF_FUNC_load_hdr_opt = 142,
	BPF_FUNC_store_hdr_opt = 143,
	BPF_FUNC_reserve_hdr_opt = 144,
	BPF_FUNC_inode_storage_get = 145,
	BPF_FUNC_inode_storage_delete = 146,
	BPF_FUNC_d_path = 147,
	BPF_FUNC_copy_from_user = 148,
	BPF_FUNC_snprintf_btf = 149,
	BPF_FUNC_seq_printf_btf = 150,
	BPF_FUNC_skb_cgroup_classid = 151,
	BPF_FUNC_redirect_neigh = 152,
	BPF_FUNC_per_cpu_ptr = 153,
	BPF_FUNC_this_cpu_ptr = 154,
	BPF_FUNC_redirect_peer = 155,
	BPF_FUNC_task_storage_get = 156,
	BPF_FUNC_task_storage_delete = 157,
	BPF_FUNC_get_current_task_btf = 158,
	BPF_FUNC_bprm_opts_set = 159,
	BPF_FUNC_ktime_get_coarse_ns = 160,
	BPF_FUNC_ima_inode_hash = 161,
	BPF_FUNC_sock_from_file = 162,
	BPF_FUNC_check_mtu = 163,
	BPF_FUNC_for_each_map_elem = 164,
	BPF_FUNC_snprintf = 165,
	BPF_FUNC_sys_bpf = 166,
	BPF_FUNC_btf_find_by_name_kind = 167,
	BPF_FUNC_sys_close = 168,
	BPF_FUNC_timer_init = 169,
	BPF_FUNC_timer_set_callback = 170,
	BPF_FUNC_timer_start = 171,
	BPF_FUNC_timer_cancel = 172,
	BPF_FUNC_get_func_ip = 173,
	BPF_FUNC_get_attach_cookie = 174,
	BPF_FUNC_task_pt_regs = 175,
	BPF_FUNC_get_branch_snapshot = 176,
	BPF_FUNC_trace_vprintk = 177,
	BPF_FUNC_skc_to_unix_sock = 178,
	BPF_FUNC_kallsyms_lookup_name = 179,
	BPF_FUNC_find_vma = 180,
	BPF_FUNC_loop = 181,
	BPF_FUNC_strncmp = 182,
	BPF_FUNC_get_func_arg = 183,
	BPF_FUNC_get_func_ret = 184,
	BPF_FUNC_get_func_arg_cnt = 185,
	BPF_FUNC_get_retval = 186,
	BPF_FUNC_set_retval = 187,
	BPF_FUNC_xdp_get_buff_len = 188,
	BPF_FUNC_xdp_load_bytes = 189,
	BPF_FUNC_xdp_store_bytes = 190,
	BPF_FUNC_copy_from_user_task = 191,
	BPF_FUNC_skb_set_tstamp = 192,
	BPF_FUNC_ima_file_hash = 193,
	BPF_FUNC_kptr_xchg = 194,
	BPF_FUNC_map_lookup_percpu_elem = 195,
	BPF_FUNC_skc_to_mptcp_sock = 196,
	BPF_FUNC_dynptr_from_mem = 197,
	BPF_FUNC_ringbuf_reserve_dynptr = 198,
	BPF_FUNC_ringbuf_submit_dynptr = 199,
	BPF_FUNC_ringbuf_discard_dynptr = 200,
	BPF_FUNC_dynptr_read = 201,
	BPF_FUNC_dynptr_write = 202,
	BPF_FUNC_dynptr_data = 203,
	BPF_FUNC_tcp_raw_gen_syncookie_ipv4 = 204,
	BPF_FUNC_tcp_raw_gen_syncookie_ipv6 = 205,
	BPF_FUNC_tcp_raw_check_syncookie_ipv4 = 206,
	BPF_FUNC_tcp_raw_check_syncookie_ipv6 = 207,
	BPF_FUNC_ktime_get_tai_ns = 208,
	BPF_FUNC_user_ringbuf_drain = 209,
	BPF_FUNC_cgrp_storage_get = 210,
	BPF_FUNC_cgrp_storage_delete = 211,
	__BPF_FUNC_MAX_ID = 212,
};

int bpftime_helper_group::add_helper_group_to_prog(bpftime_prog *prog) const
{
	for (const auto &entry : static_entries)
		prog->bpftime_prog_register_raw_helper(entry);
	return 0;
}

std::vector<int32_t> bpftime_helper_group::get_helper_ids() const
{
	std::vector<int32_t> result;
	result.reserve(static_entries.size());
	for (const auto &entry : static_entries)
		result.push_back(static_cast<int32_t>(entry.index));
	return result;
}

const bpftime_helper_group &bpftime_helper_group::get_ufunc_helper_group()
{
	static const bpftime_helper_info ufunc_helpers[] = {
		{ UFUNC_HELPER_ID_FIND_ID, "__ebpf_call_find_ufunc_id",
		  __ebpf_call_find_ufunc_id },
		{ UFUNC_HELPER_ID_DISPATCHER, "__ebpf_call_ufunc_dispatcher",
		  __ebpf_call_ufunc_dispatcher },
	};
	static const bpftime_helper_group ufunc_group(ufunc_helpers);
	return ufunc_group;
}

const bpftime_helper_group &
bpftime_helper_group::get_kernel_utils_helper_group()
{
#if defined(__linux__) && defined(__x86_64__)
	// Resolve the vDSO at registration, without binding getcpu@GLIBC_2.29.
	using getcpu_fn = int (*)(unsigned *, unsigned *, void *);
	static const auto getcpu = []() -> getcpu_fn {
		auto *h = dlopen("linux-vdso.so.1", RTLD_LAZY | RTLD_NOLOAD);
		if (!h)
			return nullptr;
		auto fn =
			reinterpret_cast<getcpu_fn>(dlsym(h, "__vdso_getcpu"));
		dlclose(h);
		return fn;
	}();
	constexpr auto bpftime_get_numa_node_id = +[]() noexcept -> uint64_t {
		unsigned node = 0;
		auto rc = getcpu ? getcpu(nullptr, &node, nullptr) :
				   syscall(SYS_getcpu, nullptr, &node, nullptr);
		return rc ? 0 : node;
	};
#endif
#define ENTRY(id, fn)                                                          \
	{                                                                      \
		BPF_FUNC_##id, "bpf_" #id, fn                                  \
	}
#define HELPER(id) ENTRY(id, bpftime_##id)
#define BPF_HELPER(id) ENTRY(id, bpf_##id)
	static const bpftime_helper_info kernel_helpers[] = {
		HELPER(probe_read),
#if defined(__linux__) && defined(__x86_64__)
		HELPER(get_numa_node_id),
#endif
		HELPER(get_smp_processor_id),
		HELPER(csum_diff),
		HELPER(xdp_adjust_head),
		HELPER(xdp_adjust_tail),
		ENTRY(probe_read_kernel, bpftime_probe_read),
		ENTRY(probe_read_user, bpftime_probe_read),
		HELPER(ktime_get_ns),
		HELPER(ktime_get_boot_ns),
		HELPER(ktime_get_tai_ns),
		HELPER(seq_write),
		HELPER(snprintf),
		HELPER(trace_printk),
		HELPER(trace_vprintk),
		HELPER(get_prandom_u32),
		HELPER(get_current_pid_tgid),
#if __linux__
		HELPER(get_current_cgroup_id),
#endif
		HELPER(get_ns_current_pid_tgid),
		BPF_HELPER(get_current_uid_gid),
		HELPER(get_current_task),
		ENTRY(get_current_task_btf, bpftime_get_current_task),
		HELPER(get_current_comm),
		HELPER(override_return),
		HELPER(strncmp),
		HELPER(probe_write_user),
		HELPER(set_retval),
		{ BPF_FUNC_probe_read_user_str, "bpf_probe_read_str",
		  bpf_probe_read_str },
		ENTRY(probe_read_kernel_str, bpf_probe_read_str),
		{ BPF_FUNC_probe_read_str, "bpf_probe_str",
		  bpf_probe_read_str },
		HELPER(get_stack),
		HELPER(get_stackid),
		BPF_HELPER(ktime_get_coarse_ns),
		BPF_HELPER(ringbuf_reserve),
		BPF_HELPER(ringbuf_submit),
		BPF_HELPER(ringbuf_discard),
		BPF_HELPER(perf_event_output),
		BPF_HELPER(ringbuf_output),
		BPF_HELPER(ringbuf_query),
		HELPER(tail_call),
		HELPER(get_attach_cookie),
		HELPER(get_func_ip),
	};
#undef BPF_HELPER
#undef HELPER
#undef ENTRY
	static const bpftime_helper_group kernel_helper_group(kernel_helpers);
	return kernel_helper_group;
}

const bpftime_helper_group &bpftime_helper_group::get_shm_maps_helper_group()
{
	static const bpftime_helper_info shm_maps_helpers[] = {
		{ BPF_FUNC_map_lookup_elem, "bpf_map_lookup_elem", bpftime_map_lookup_elem_helper },
		{ BPF_FUNC_map_update_elem, "bpf_map_update_elem", bpftime_map_update_elem_helper },
		{ BPF_FUNC_map_delete_elem, "bpf_map_delete_elem", bpftime_map_delete_elem_helper },
		{ BPF_FUNC_map_push_elem, "bpf_map_push_elem", bpftime_map_push_elem_helper },
		{ BPF_FUNC_map_pop_elem, "bpf_map_pop_elem", bpftime_map_pop_elem_helper },
		{ BPF_FUNC_map_peek_elem, "bpf_map_peek_elem", bpftime_map_peek_elem_helper },
		{ BPF_FUNC_map_lookup_percpu_elem, "bpf_map_lookup_percpu_elem", bpftime_map_lookup_percpu_elem_helper },
	};
	static const bpftime_helper_group shm_maps_group(shm_maps_helpers);
	return shm_maps_group;
}

#ifdef ENABLE_BPFTIME_VERIFIER
std::map<int32_t, verifier::BpftimeHelperProrotype> get_ufunc_helper_protos()
{
	using namespace verifier;
	std::map<int32_t, BpftimeHelperProrotype> result;
	result[UFUNC_HELPER_ID_FIND_ID] = BpftimeHelperProrotype{
		.name = "__ebpf_call_find_ufunc_id",
		.return_type = EBPF_RETURN_TYPE_INTEGER,
		.argument_type = { EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM_OR_NULL,
				   EBPF_ARGUMENT_TYPE_DONTCARE,
				   EBPF_ARGUMENT_TYPE_DONTCARE,
				   EBPF_ARGUMENT_TYPE_DONTCARE,
				   EBPF_ARGUMENT_TYPE_DONTCARE }
	};

	result[UFUNC_HELPER_ID_DISPATCHER] = BpftimeHelperProrotype{
		.name = "__ebpf_call_ufunc_dispatcher",
		.return_type = EBPF_RETURN_TYPE_INTEGER,
		.argument_type = { EBPF_ARGUMENT_TYPE_ANYTHING,
				   EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM_OR_NULL,
				   EBPF_ARGUMENT_TYPE_DONTCARE,
				   EBPF_ARGUMENT_TYPE_DONTCARE,
				   EBPF_ARGUMENT_TYPE_DONTCARE }
	};

	return result;
}
#endif

} // namespace bpftime

int bpftime_get_current_thread_cookie(uint64_t *out)
{
	auto cookie = bpf_attach_ctx::current_cookie();
	if (cookie && out)
		*out = *cookie;
	return cookie.has_value();
}

namespace bpftime
{
constinit bpftime_shm_holder shm_holder;
static auto &session = shm_holder.global_shared_memory;

const runtime_config &bpftime_get_runtime_config()
{
	return session.get_runtime_config();
}
void bpftime_set_runtime_config(runtime_config &&cfg)
{
	session.set_runtime_config(std::move(cfg));
}
extern "C" {
const BootstrapConfig *agent_config()
{
	return &get_agent_bootstrap_config();
}

bool read_agent_epoch(uint64_t *epoch)
{
	*epoch = session.read_epoch_seq();
	return *epoch != BPFTIME_EPOCH_SEQ_MISSING;
}

bool bpftime_agent_pid(int pid, bool add)
{
	return add ? session.add_pid_into_alive_agent_set(pid) :
		     session.remove_pid_from_alive_agent_set(pid);
}

int bpftime_with_shm_lock(int (*apply)(const char *), const char *data)
{
	shm_lifecycle_lock lock(get_global_shm_name(), true);
	return lock.owns_lock() ? apply(data) : -EAGAIN;
}

const char *bpftime_shm_open() noexcept
{
	bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
	if (!bpftime_global_shm_is_initialized()) {
		return nullptr;
	}
	return bpftime_get_runtime_config().get_logger_output_path();
}
}

extern "C" bool bpftime_host_init(int mode) noexcept
{
	reload_agent_bootstrap_config_from_env();
	std::destroy_at(&session);
	std::construct_at(&session, get_global_shm_name(), shm_open_type(mode));
	if (!session.local_generation())
		return false;

	// Clients only look up the optional ring, even if the allocator is busy.
	LogRing *ring = nullptr;
	if (session.get_manager()) {
		auto &mem = session.get_managed_segment();
		constexpr auto name = "bpftime_log_ring_v1";
		try {
			ring = session.get_open_type() == shm_open_type::SHM_OPEN_ONLY ?
				       mem.find<LogRing>(name).first :
				       shm_find_or_construct<LogRing>(mem, name);
		} catch (const std::bad_alloc &) {
			// A full segment still supports tracing without diagnostics.
		}
	}
	bpftime_bind_log_ring(ring);
	BPFTIME_LOG_INFO("Global shm initialized");
	return true;
}
extern "C" void bpftime_host_destroy() noexcept
{
	bpftime_gpu_before_shm_unmap();
	std::destroy_at(&session);
	std::construct_at(&session);
}
extern "C" const char *bpftime_host_shm_name()
{
	return get_global_shm_name();
}

// Default-priority callbacks still need the mapping during process exit.
static __attribute__((destructor(101))) void detach_session()
{
	if (!bpftime_global_shm_is_initialized())
		return;
	if (session.get_open_type() != shm_open_type::SHM_OPEN_ONLY)
		return bpftime_destroy_global_shm();
	attach::process_attach_callbacks_suppressed.store(true);
	session.remove_pid_from_alive_agent_set(getpid());
}
extern "C" const ebpf_inst *bpftime_host_code(int fd, size_t *n, int *type,
					      const char **name)
{
	if (!session.is_exist_fake_fd(fd))
		return nullptr;
	auto *p = session.find_handler<bpf_prog_handler>(fd);
	if (!p)
		return nullptr;
	*n = p->insns.size();
	*type = int(p->type);
	*name = p->name;
	return p->insns.data();
}
extern "C" const int32_t *bpftime_host_entries(int fd, size_t *n)
{
	auto *m = session.is_exist_fake_fd(fd) ?
			  session.try_get_map_handler(fd) :
			  nullptr;
	auto *array = m ? m->try_get_prog_array_impl() : nullptr;
	if (!array)
		return nullptr;
	*n = array->entries;
	return reinterpret_cast<const int32_t *>(array->data.get());
}
extern "C" int bpftime_host_next_live(int start)
{
	auto *m = session.get_manager();
	return m ? m->next_live(start) : -1;
}
// Typed segment operations contain allocation failures before returning to
// Rust.
struct map_binding {
	const bpf_map_handler &map;
	managed_shared_memory &mem;
	void *raw;
	const MapPlan &p;
	template <class T, class... Args> int storage(Args &&...args)
	{
		if (raw)
			mem.destroy_ptr(static_cast<T *>(raw));
		else {
			auto *ptr =
				shm_construct<T>(mem, anonymous_instance,
						 std::forward<Args>(args)...);
			if constexpr (std::is_same_v<T, array_map_impl> ||
				      std::is_same_v<T, hash_map_impl>)
				map.data = ptr->data;
			map.install_external_map_impl(ptr, mem);
		}
		return 0;
	}
};
extern "C" {
#define MAP_STORAGE(name, T, ...)                                              \
	int bpftime_host_##name(map_binding &b)                                \
	try {                                                                  \
		return b.storage<T>(__VA_ARGS__);                              \
	} catch (const std::bad_alloc &) {                                     \
		return -ENOMEM;                                                \
	}
MAP_STORAGE(array, array_map_impl, b.mem, b.p)
MAP_STORAGE(hash, hash_map_impl, b.mem, b.p)
MAP_STORAGE(queue, queue_stack_map_data, b.mem, b.p)
MAP_STORAGE(ring, ringbuf_map_impl, b.p.entries, b.mem)
MAP_STORAGE(bloom, bloom_filter_map_data, b.mem, b.p.size, b.p.entries,
	    b.p.hashes, BloomHashAlgorithm::JHASH)
MAP_STORAGE(trace, stack_trace_map_data, b.mem, b.p.key, b.p.size, b.p.entries)
MAP_STORAGE(trie, lpm_trie_storage, shm_init_ctx(b.mem), b.p.key, b.p.size,
	    b.p.entries)
#undef MAP_STORAGE
int bpftime_host_kernel(map_binding &b)
try {
	if (b.raw) {
		bpftime_kernel_user_map_free(b.p.ty, b.raw, b.mem);
		return 0;
	}
	int rc = 0;
	auto *ptr = bpftime_kernel_user_map_alloc(b.p.id, b.map.name,
						  b.map.attr, b.mem, &rc);
	if (ptr)
		b.map.install_external_map_impl(ptr, b.mem);
	return ptr ? 0 : rc;
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
int bpftime_host_gpu(map_binding &b)
try {
	return bpftime_gpu_map_alloc(b.p.id, b.map.name, &b.map.attr);
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
int bpftime_host_extension(map_binding &b, const bpftime_map_ops *ops)
try {
	return ops->alloc_map(b.p.id, b.map.name, b.map.attr);
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
bool bpftime_host_extensions_enabled()
{
	return bpftime_get_runtime_config().allow_non_buildin_map_types;
}
void bpftime_host_detach(map_binding &b, map_refs *last)
{
	b.mem.destroy_ptr(last);
	b.map.map_impl_ptr = nullptr;
	b.map.map_refcnt_ptr = nullptr;
	b.map.data = nullptr;
}
}
#ifdef BPFTIME_BUILD_WITH_LIBBPF
static constexpr bool with_libbpf = true;
#else
static constexpr bool with_libbpf = false;
#endif
#define CHECK_MAP_TYPE(name, id)                                               \
	static_assert(static_cast<int>(bpf_map_type::BPF_MAP_TYPE_##name) ==   \
		      id);
BPFTIME_RS_MAP_TYPES(CHECK_MAP_TYPE)
#undef CHECK_MAP_TYPE

int bpf_map_handler::map_init(managed_shared_memory &mem)
{
	map_binding b{ *this, mem, map_impl_ptr.get(), plan };
	return bpftime_rs_map_init(&b, &plan, b.raw, id, int(type),
				   attr.key_size, attr.value_size,
				   attr.max_ents, attr.flags, attr.map_extra,
				   getpagesize(), with_libbpf);
}
void bpf_map_handler::map_free(managed_shared_memory &mem) const
{
	map_binding b{ *this, mem, map_impl_ptr.get(), plan };
	bpftime_rs_map_free(&b, &plan, b.raw, map_refcnt_ptr.get());
}
int bpftime_register_map_ops(int type, bpftime_map_ops *ops)
{
	return bpftime_rs_register_map_ops(type, ops);
}
void bpf_map_handler::install_external_map_impl(
	void *raw, managed_shared_memory &mem) const
{
	map_impl_ptr = raw;
	if (!map_refcnt_ptr)
		map_refcnt_ptr =
			shm_construct<map_refs>(mem, anonymous_instance);
}
extern "C" {
int32_t *bpftime_host_fd_slot()
{
	static thread_local int32_t slot;
	return &slot;
}
void *bpftime_host_pool(lpm_trie_storage *s)
{
	return s->pool.data();
}
StackTraceMap bpftime_host_trace_view(stack_trace_map_data *s)
{
	return s->view();
}
BloomFilter bpftime_host_bloom_view(bloom_filter_map_data *b)
{
	return { b->_value_size,
		 b->_nr_hashes,
		 b->_hash_seed,
		 b->_bit_array_mask,
		 1,
		 b->bit_array.data() };
}
QueueStackMap bpftime_host_queue_view(queue_stack_map_data *q, bool stack)
{
	return { uint8_t(stack), q->_value_size, q->_max_entries,
		 q->data.data(), &q->state };
}
bpftime_shm_lock_t *bpftime_host_hash_locks(hash_map_impl *h)
{
	return h->locks;
}
bpftime_shm_lock_t *bpftime_host_queue_lock(queue_stack_map_data *q)
{
	return &q->lock;
}
bpftime_shm_lock_t *bpftime_host_trie_lock(lpm_trie_storage *s)
{
	return &s->write_lock;
}

void *bpftime_host_kernel_lookup(int type, void *raw, const void *key)
{
	return bpftime_kernel_user_map_lookup(type, raw, key);
}
long bpftime_host_kernel_update(int type, void *raw, const void *k,
				const void *v, uint64_t f)
{
	return bpftime_kernel_user_map_update(type, raw, k, v, f);
}
long bpftime_host_kernel_delete(int type, void *raw, const void *k)
{
	return bpftime_kernel_user_map_delete(type, raw, k);
}
int bpftime_host_kernel_next(int type, void *raw, const void *k, void *v)
{
	return bpftime_kernel_user_map_next_key(type, raw, k, v);
}
}
} // namespace bpftime
// Keep the original C++ registration symbol for existing clients.
extern "C" int bpftime_register_map_ops(int type, bpftime::bpftime_map_ops *ops)
{
	return bpftime::bpftime_register_map_ops(type, ops);
}

using namespace bpftime;
// The public C entry points read only the three leading link fields.
static_assert(offsetof(bpf_link_create_args, prog_fd) == 0 &&
	      offsetof(bpf_link_create_args, target_fd) == 4 &&
	      offsetof(bpf_link_create_args, attach_type) == 8);
static_assert(sizeof(shm_open_type) == sizeof(int32_t));
extern "C" int bpftime_host_is(int fd, int kind)
{
	auto *mgr = session.get_manager();
	auto *v = mgr && mgr->is_allocated(fd) ? mgr->lookup(fd) : nullptr;
	return v && v->index() == size_t(kind);
}
extern "C" int bpftime_host_map_type(int fd)
{
	auto *m = session.try_get_map_handler(fd);
	return m ? int(m->type) : -1;
}
extern "C" uint32_t bpftime_map_value_size_from_syscall(int fd)
{
	auto *m = session.try_get_map_handler(fd);
	return m ? m->get_userspace_value_size() : 0;
}
const void *bpftime_map_lookup_elem_with_origin(int fd, const void *key,
						bool from_syscall)
{
	return session.bpf_map_lookup_elem(fd, key, from_syscall);
}

long bpftime_map_update_elem_with_origin(int fd, const void *key,
					 const void *value, uint64_t flags,
					 bool from_syscall)
{
	return session.bpf_map_update_elem(fd, key, value, flags,
					      from_syscall);
}

long bpftime_map_delete_elem_with_origin(int fd, const void *key,
					 bool from_syscall)
{
	auto *map = session.try_get_map_handler(fd);
	return map ? map->map_delete_elem(key, from_syscall) : -ENOENT;
}

extern "C" const void *bpftime_host_map_lookup_percpu(int fd, const void *key,
						      uint32_t cpu) noexcept
{
	auto *map = session.try_get_map_handler(fd);
	return map ? map->map_lookup_percpu_elem(key, cpu) : nullptr;
}

extern "C" long bpftime_host_queue_op(int fd, int op, void *value,
				      uint64_t flags) noexcept
{
	auto *map = session.try_get_map_handler(fd);
	if (!map)
		return -ENOENT;
	if (op == 2)
		return map->map_push_elem(value, flags, false);
	return op == 3 ? map->map_pop_elem(value) : map->map_peek_elem(value);
}

extern "C" long bpftime_map_lookup_and_delete_elem(int fd, const void *key,
						   void *value)
{
	auto *handler = session.try_get_map_handler(fd);
	return handler ? handler->map_lookup_and_delete_elem(key, value, true) :
			 -ENOENT;
}

extern "C" int bpftime_map_get_next_key(int fd, const void *key, void *next_key)
{
	auto *handler = session.try_get_map_handler(fd);
	return handler ? handler->bpf_map_get_next_key(key, next_key, true) :
			 -ENOENT;
}

extern "C" int bpftime_map_get_info(int fd, bpftime::bpf_map_attr *out_attr,
				    const char **out_name,
				    bpftime::bpf_map_type *type)
{
	auto *handler = session.try_get_map_handler(fd);
	if (handler == nullptr)
		return -ENOENT;
	if (out_attr)
		*out_attr = handler->attr;
	if (out_name)
		*out_name = handler->name;
	if (type)
		*type = handler->type;
	return 0;
}

extern "C" void bpftime_host_prog_changed()
{
	if (auto *ring = session.get_async_tail_call_ring())
		ring->prog_array_gen.fetch_add(1, std::memory_order_release);
}

extern "C" void *bpftime_get_array_map_raw_data(int fd)
{
	auto *map = session.try_get_map_handler(fd);
	auto *array =
		map ? map->try_get_array_map_impl().value_or(nullptr) : nullptr;
	return array ? array->get_raw_data() : nullptr;
}
ringbuf_map_impl *bpftime_shm::try_get_ringbuf_map_impl(int fd) const
{
	auto *map = find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_RINGBUF);
	return map ? static_cast<ringbuf_map_impl *>(map->get_map_impl_raw()) :
		     nullptr;
}
extern "C" RingView bpftime_host_ring_view(int fd)
{
	auto *r = session.try_get_ringbuf_map_impl(fd);
	return r ? RingView{ r->data.get(), r->consumer_pos.get(),
			     r->producer_pos.get(), r->max_ent,
			     &r->reserve_lock } :
		   RingView{};
}
extern "C" int bpftime_shared_perf_event_output(int fd, const void *buf,
						size_t size)
{
	auto *map = session.try_get_map_handler(fd);
	return map && map->type == bpftime::bpf_map_type::
					       BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY ?
		       bpftime_kernel_user_perf_output(map->get_map_impl_raw(),
						       buf, size) :
		       -EINVAL;
}
extern "C" uint32_t bpftime_host_key_size(int fd)
{
	auto *m = session.try_get_map_handler(fd);
	return m ? m->attr.key_size : UINT32_MAX;
}

// Only the native variant owns payload construction and destruction.
int bpftime_maps_create(int fd, const char *name, bpf_map_attr attr)
{
	return bpftime_rs_add_map(nullptr, fd, name, &attr);
}
extern "C" int bpftime_host_install(bpftime_shm *local, int fd,
				    const HandlerInit *init) noexcept
try {
	const auto &a = *init;
	auto &shm = local ? *local : session;
	auto &mem = shm.get_managed_segment();
	auto &mgr = *shm.get_manager();
	auto put = [&](handler_variant h) {
		return mgr.set_handler(fd, std::move(h), mem);
	};
	using enum bpf_event_type;
	switch (a.kind) {
	case 1: {
		auto *src = !a.payload && mgr.is_allocated(a.id) ?
				    shm.try_get_map_handler(a.id) : nullptr;
		if (!a.payload && (!src || fd == a.id))
			return -EBADF;
		auto &attr =
			src ? src->attr :
			      *static_cast<const bpf_map_attr *>(a.payload);
#ifdef ENABLE_BPFTIME_VERIFIER
		auto descriptors = verifier::get_map_descriptors();
		if (!src || descriptors.contains(a.id)) {
			auto &d = descriptors[fd];
			d = src ? descriptors.at(a.id) :
				  verifier::BpftimeMapDescriptor{
					  .original_fd = fd,
					  .type = uint32_t(attr.type),
					  .key_size = attr.key_size,
					  .value_size = attr.value_size,
					  .max_entries = attr.max_ents,
					  .inner_map_fd = UINT32_MAX
				  };
			d.original_fd = fd;
			verifier::set_map_descriptors(descriptors);
		}
#endif
		handler_variant pending;
		auto &map = pending.emplace<bpf_map_handler>(
			fd, src ? src->name : a.name, mem, attr);
		if (src && src->can_share_map_impl()) {
			map.share_map_impl_from(*src);
			src->inc_map_refcount();
		} else if (src &&
			   shm_name_length(src->name) + 4 < sizeof(map.name)) {
			std::memcpy(map.name, "dup_", 4);
			std::memcpy(map.name + 4, src->name,
				    shm_name_length(src->name) + 1);
		}
		int rc = mgr.set_handler(fd, std::move(pending), mem, a.slot >= 0);
		// A failed reservation can leave a shared reference in pending.
		if (rc < 0 && map.can_share_map_impl())
			map.map_free(mem);
		return rc;
	}
	case 2:
		if (a.payload && a.slot < 0)
			return put(bpf_link_handler(
				*static_cast<const bpf_link_create_args *>(
					a.payload)));
		return put(bpf_link_handler(
			a.ty, a.id,
			a.payload ?
				std::optional(*static_cast<const uint64_t *>(
					a.payload)) :
				std::nullopt,
			a.slot));
	case 3:
		if (a.aux > mem.get_size() / sizeof(ebpf_inst))
			return -ENOMEM;
		return put(bpf_prog_handler(
			mem, static_cast<const ebpf_inst *>(a.payload), a.aux,
			a.name, a.ty));
	case 5:
		return put(bpf_perf_event_handler(a.ty, a.name, a.slot));
	}
	switch (bpf_event_type(a.ty)) {
	case PERF_TYPE_SOFTWARE:
		return put(bpf_perf_event_handler(a.id, int32_t(a.aux),
						  int64_t(a.value), mem));
	case PERF_TYPE_TRACEPOINT:
		return put(bpf_perf_event_handler(a.id, int32_t(a.value), mem));
	case BPF_TYPE_KPROBE:
	case BPF_TYPE_KRETPROBE:
		return put(
			bpf_perf_event_handler(a.ty == int(BPF_TYPE_KRETPROBE),
					       a.value, a.name, a.aux, a.slot));
	default:
		int rc = put(bpf_perf_event_handler(
			bpf_event_type(a.ty), a.value, a.id, a.name, mem,
			a.ty >= int(BPF_TYPE_UPROBE_OVERRIDE), a.aux, a.slot));
		if (rc >= 0 && (a.ty == int(BPF_TYPE_UPROBE) ||
				a.ty == int(BPF_TYPE_URETPROBE)))
			BPFTIME_LOG_INFO(
				"Created uprobe/uretprobe perf event handler, module name {}, offset {:x}",
				a.name, a.value);
		return rc;
	}
} catch (const std::bad_alloc &) {
	return -ENOMEM;
} catch (...) {
	return -EINVAL;
}

extern "C" void *bpftime_host_perf_alloc(segment_header *mem, size_t bytes,
					 size_t page) noexcept
{
	return mem ? mem->allocate_aligned(bytes, page, std::nothrow) : nullptr;
}

extern "C" bool *bpftime_host_enabled(int fd)
{
	auto *event = session.find_handler<bpf_perf_event_handler>(fd);
	return event ? &event->enabled : nullptr;
}
int bpftime_is_software_perf_event(int fd)
{
	return session.try_get_software_perf_data(fd) != nullptr;
}
int bpftime_perf_event_output(int fd, const void *buf, size_t size)
{
	auto *event = session.find_handler<bpf_perf_event_handler>(fd);
	if (!event)
		return -EINVAL;
	auto *sw = event->try_get_software_perf_data();
	return sw ? sw->output_data(buf, size) : -ENOTSUP;
}
int bpftime_configure_software_perf_event(int fd, uint64_t period, bool freq,
					  int pid, bool enabled)
{
	auto *event = session.try_get_software_perf_data(fd);
	if (!event)
		return -EINVAL;
	event->sample_period_or_freq = period;
	event->is_freq = freq;
	event->target_pid = pid;
	return bpftime_rs_perf_set_enabled(bpftime_host_enabled(fd), enabled);
}
void *bpftime_get_software_perf_event_raw_buffer(int fd, size_t bytes, int *err)
{
	auto *event = session.try_get_software_perf_data(fd);
	if (!event && err)
		*err = -EINVAL;
	return event ? event->ensure_mmap_buffer(bytes, err) : nullptr;
}

namespace bpftime
{
void segment_header::allocation_failed()
{
	throw std::bad_alloc();
}
void set_handle_fd_reserve_hook(handle_fd_reserve_hook h)
{
	reserve_fd = h;
}
void set_handle_fd_release_hook(handle_fd_release_hook h)
{
	release_fd = h;
}
} // namespace bpftime
void bpftime_close(int fd)
{
	session.close_fd(fd);
}
extern "C" int bpftime_host_slot(bpftime_shm *p, int fd)
{
	auto &s = p ? *p : session;
	if (!s.get_manager())
		return -ENOENT;
	return fd < 0 ? s.allocate_unused_slot() : fd;
}
extern "C" void bpftime_host_release(int fd)
{
	session.release_unused_slot(fd);
}
extern "C" int bpftime_host_name(bpftime_shm *p, const char *name, int idx)
{
	auto *mgr = (p ? *p : session).get_manager();
	if (!mgr)
		return -ENOENT;
	if (name)
		return mgr->store_long_name(name);
	mgr->release_long_name(idx);
	return 0;
}
