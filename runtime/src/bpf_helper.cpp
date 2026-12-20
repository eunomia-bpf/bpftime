/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_attach_ctx.hpp"
#include "base_attach_impl.hpp"
#include "handler/map_handler.hpp"
#include "linux/bpf.h"
#include <algorithm>
#if __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#elif __linux__
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#endif
#include "bpftime_helper_group.hpp"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>

#include "platform_utils.hpp"
#include "spdlog/spdlog.h"
#include <cstring>
#include <cstdlib>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include "bpftime_shm.hpp"
#include "bpftime_internal.h"
#include <vector>
#include <utility>
#include <bpftime_shm_internal.hpp>
#include <chrono>
#include "bpftime_runtime_rs.h"

#define PATH_MAX 4096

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
bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept;
__attribute__((weak)) bpftime::bpf_attach_ctx *
try_get_global_attach_ctx() noexcept
{
	return nullptr;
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
static __thread const void *bpftime_current_synthetic_task_base
	__attribute__((tls_model("initial-exec"))) = nullptr;
static __thread size_t bpftime_current_synthetic_task_size
	__attribute__((tls_model("initial-exec"))) = 0;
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
		auto base = (uintptr_t)bpftime_current_synthetic_task_base;
		auto len = bpftime_current_synthetic_task_size;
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

#if defined(__linux__)
// Isolated per-thread PRNG state in initial-exec TLS: never touches __tls_get_addr,
// takes no lock, allocates no heap memory, and leaves host rand() untouched.
static __thread uint64_t bpftime_prng_state
	__attribute__((tls_model("initial-exec"))) = 0;
#else
static thread_local uint64_t bpftime_prng_state = 0;
#endif

// Pure userspace seeding (zero active syscalls):
// combines vDSO CLOCK_MONOTONIC, hardware cycle/virtual counter, TLS/stack ASLR
// addresses, and a monotonic per-seed sequence counter through SplitMix64.
static __attribute__((cold, noinline)) uint64_t prng_seed() noexcept
{
	timespec ts{};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	uint64_t hw = 0;
#if defined(__x86_64__)
	hw = __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
	__asm__ volatile("mrs %0, cntvct_el0" : "=r"(hw));
#endif
	return bpftime_rs_prng_seed(
		ts.tv_sec * 1000000000ULL + ts.tv_nsec,
		hw ^ uintptr_t(&bpftime_prng_state), uintptr_t(&ts));
}

uint64_t bpftime_get_prandom_u32() noexcept
{
	if (unlikely(!bpftime_prng_state))
		bpftime_prng_state = prng_seed();
	return bpftime_rs_prandom_u32(&bpftime_prng_state);
}

uint64_t bpftime_ktime_get_boot_ns(uint64_t, uint64_t, uint64_t, uint64_t,
				   uint64_t) noexcept
{
	timespec spec{};
#ifdef CLOCK_BOOTTIME
	if (clock_gettime(CLOCK_BOOTTIME, &spec) == 0)
		return spec.tv_sec * (uint64_t)1000000000 + spec.tv_nsec;
#endif
	clock_gettime(CLOCK_MONOTONIC, &spec);
	return spec.tv_sec * (uint64_t)1000000000 + spec.tv_nsec;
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
		local_identity = host_identity = bpftime_prng_state = 0;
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
	if (stat(path, &st) || (!dev && !S_ISDIR(st.st_mode)))
		return 0;
	if (dev)
		*dev = st.st_dev;
	return st.st_ino;
}
#endif

// Fill both views together. Never cache if the fork handler failed.
static __attribute__((cold, noinline)) uint64_t read_identity(bool local) noexcept
{
#if __linux__
	uint32_t tid = syscall(SYS_gettid);
#else
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
#endif
	const bool cache = bpftime_identity_atfork_status == 0;
	const uint64_t id = (uint64_t(cache ? bpftime_cached_tgid : getpid()) << 32) | tid;
	uint64_t host = id;
#if __linux__
	const auto &config = bpftime::get_agent_bootstrap_config();
	if (config.host_procfs[0])
		host = bpftime_rs_host_identity(&config, id);
#endif
	if (cache) {
		local_identity = id;
		host_identity = host;
	}
	return local ? id : host;
}

uint64_t bpftime_host_local_identity() noexcept
{
	return local_identity ? local_identity : read_identity(true);
}

uint64_t bpftime_get_current_pid_tgid(uint64_t, uint64_t, uint64_t, uint64_t,
				      uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov && ov->pid > 0)
		return (uint64_t(uint32_t(ov->pid)) << 32) | uint32_t(ov->tid);
	return host_identity ? host_identity : read_identity(false);
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
struct task_struct_layout {
	size_t size = 64 * 1024;
	long tpbase = -1;
	long pid = -1;
	long tgid = -1;
};
// Layout comes from kernel BTF, parsed by the libbpf-backed attach library
// through the weak resolver below. When the library is absent (a libbpf-free
// or macOS build) the resolver returns false and the conservative defaults
// stay in place, so the caller falls back to its architecture constants.
static const task_struct_layout &resolve_task_layout()
{
	static const task_struct_layout layout = []() {
		task_struct_layout result;
		unsigned long task_size = result.size;
		bpftime::bpftime_resolve_kernel_task_layout(
			&task_size, &result.tpbase, &result.pid, &result.tgid);
		result.size = task_size;
		return result;
	}();
	return layout;
}

long bpftime_get_current_task_tpbase_offset() noexcept
{
	long offset = resolve_task_layout().tpbase;
	if (offset >= 0)
		return offset;
#if defined(__x86_64__)
	return 0x14d0;
#else
	return 0x8c0;
#endif
}
#endif

uint64_t bpftime_get_current_task(uint64_t, uint64_t, uint64_t, uint64_t,
				  uint64_t) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	// Keep the per-thread task storage on the heap through a pthread key
	// instead of a thread_local buffer. This library can be linked into a
	// dlopen'ed module that carries initial-exec TLS; a multi-KB thread_local
	// would land in its static TLS block and exhaust the limited static TLS
	// surplus ("cannot allocate memory in static TLS block").
	// Size and thread-pointer slot of the synthetic task_struct, from kernel
	// BTF when available so programs that read the TLS base through
	// task_struct (thread.fsbase / thread.uw.tp_value) see the real value.
	static const auto &task_layout = resolve_task_layout();
	static const size_t task_storage_size = task_layout.size;
	static pthread_key_t task_key;
	static const int task_key_status = pthread_key_create(&task_key, free);
	if (task_key_status != 0)
		return 0;
	uint8_t *task = static_cast<uint8_t *>(pthread_getspecific(task_key));
	if (task == nullptr) {
		void *raw = nullptr;
		if (posix_memalign(&raw, 64, task_storage_size) != 0)
			return 0;
		task = static_cast<uint8_t *>(raw);
		memset(task, 0, task_storage_size);
		if (pthread_setspecific(task_key, task) != 0) {
			free(task);
			return 0;
		}
		bpftime_current_synthetic_task_base = task;
		bpftime_current_synthetic_task_size = task_storage_size;
	}
	static const size_t tpbase_offset = [] {
		const auto &config = bpftime::get_agent_bootstrap_config();
		if (config.has_system_analysis_tpbase_offset &&
		    config.system_analysis_tpbase_offset <=
			    task_storage_size - sizeof(void *))
			return (size_t)config.system_analysis_tpbase_offset;
		long resolved = bpftime_get_current_task_tpbase_offset();
		return (size_t)resolved <=
				       task_storage_size - sizeof(void *) ?
			       (size_t)resolved :
			       SIZE_MAX;
	}();
	// Kernel task fields and helper 14 describe the same cached host
	// identity. Refresh copied fields after fork as well as on ordinary
	// helper calls.
	if (task_layout.pid >= 0 || task_layout.tgid >= 0) {
		uint64_t identity = bpftime_get_current_pid_tgid(0, 0, 0, 0, 0);
		uint32_t pid = identity, tgid = identity >> 32;
		if (task_layout.pid >= 0)
			memcpy(task + task_layout.pid, &pid, sizeof(pid));
		if (task_layout.tgid >= 0)
			memcpy(task + task_layout.tgid, &tgid, sizeof(tgid));
	}
	if (tpbase_offset != SIZE_MAX) {
		void *thread_pointer = __builtin_thread_pointer();
		if (const auto *ov = bpftime::current_perf_sample_override;
		    ov != nullptr) {
			thread_pointer =
				reinterpret_cast<void *>(static_cast<uintptr_t>(
					ov->fsbase));
		}
		memcpy(task + tpbase_offset, &thread_pointer,
		       sizeof(thread_pointer));
	}
	return (uint64_t)(uintptr_t)task;
#else
	return 0;
#endif
}

uint64_t bpf_get_current_uid_gid(uint64_t, uint64_t, uint64_t, uint64_t,
				 uint64_t) noexcept
{
	// Credentials can change after startup, so query them on every call.
	return (static_cast<uint64_t>(getgid()) << 32) |
	       static_cast<uint32_t>(getuid());
}

uint64_t bpftime_ktime_get_ns(uint64_t, uint64_t, uint64_t, uint64_t,
			      uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->ktime_ns != 0)
		return ov->ktime_ns;
	auto now = std::chrono::steady_clock::now();
	auto ns = std::chrono::time_point_cast<std::chrono::nanoseconds>(now);
	return ns.time_since_epoch().count();
}

// Copy a task name into the caller buffer with bpf_get_current_comm
// semantics. strncpy alone leaves the destination without a terminator
// when the name fills the whole buffer, so the last byte is forced to
// NUL. A zero-sized buffer must not be touched at all.
static uint64_t copy_comm(uint64_t buf, size_t size, const char *comm)
{
	if (!comm || (size && !buf))
		return 1;
	if (size)
		strncpy(reinterpret_cast<char *>(buf), comm, size)[size - 1] = 0;
	return 0;
}

static const char *read_comm(char (&path)[PATH_MAX])
{
	auto len = readlink("/proc/self/exe", path, sizeof(path) - 1);
	if (len < 0)
		return nullptr;
	path[len] = 0;
	return bpftime_rs_basename(path, len);
}

#if __linux__
// Process-wide cache of the executable basename reported by
// bpf_get_current_comm. It deliberately stays in BSS with pthread_once
// publication so every failure mode of the previous std::string cache
// (removed by #723) is absent:
//  - no heap allocation on any call, so an uprobe on malloc/mmap/brk cannot
//    re-enter a held allocator lock (the first call stays allocation-free,
//    covered by the [reentry] unit test);
//  - pthread_once orders the first publication, so concurrent first calls
//    cannot race on the buffer;
//  - execve replaces the whole address space and rebuilds this BSS state, so
//    the new image always resolves its own name; fork inherits an equally
//    valid name because /proc/self/exe does not change across fork.
// The init routine performs only a raw readlink syscall and string scans, so
// a thread blocked in pthread_once cannot wait on an allocator lock.
//
// pthread_once is not async-signal-safe: the cache relies on being called from
// ordinary thread context (the frida backend). Trap-backend BPF links run in
// SIGTRAP context and admit only an audited async-signal-safe helper set
// (see attach/trap_uprobe_attach_impl/README.md), so this helper must be
// re-audited before ever being admitted there.
//
// A fork concurrent with another thread running the once routine would let
// the child inherit an in-progress control word with no thread to finish it.
// The atfork child handler resets the cache, mirroring the pid/tgid cache
// handling from #812.
// No guard variable or atexit registration. pthread_once owns the buffer
// until publication and only the single surviving thread resets it at fork.
static constinit pthread_once_t comm_once = PTHREAD_ONCE_INIT;
static char comm_path[PATH_MAX];
static const char *comm_name;
static const int current_comm_atfork_status = pthread_atfork(nullptr, nullptr, [] {
	comm_once = PTHREAD_ONCE_INIT;
	comm_name = nullptr;
});
#endif

static __attribute__((noinline)) uint64_t
read_current_comm_fallback(uint64_t buf, uint64_t size)
{
	// This helper can run from an allocation callback (for example an
	// uprobe on malloc/mmap) while libc already holds an allocator lock.
	// A lazily initialized std::string takes the heap on its first long
	// value, which re-enters the allocator and can self-deadlock. The
	// fallback path resolves the name into a stack buffer without heap.
	char path[PATH_MAX];
	return copy_comm(buf, size, read_comm(path));
}

uint64_t bpftime_get_current_comm(uint64_t buf, uint64_t size, uint64_t,
				  uint64_t, uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override; ov && ov->comm)
		return copy_comm(buf, size, ov->comm);
#if __linux__
	// Bypass a possibly inherited in-progress once word if atfork failed.
	if (current_comm_atfork_status == 0) {
		pthread_once(&comm_once, [] { comm_name = read_comm(comm_path); });
		if (comm_name)
			return copy_comm(buf, size, comm_name);
	}
#endif
	// Retry per call if the first resolution failed (e.g. /proc unavailable).
	return read_current_comm_fallback(buf, size);
}
// Converted userspace map backends return negative kernel errno values
// directly (-EEXIST/-ENOENT/-E2BIG/-ENOTSUP) without touching errno.
// Pass those straight through to BPF programs; only legacy backends that still
// return -1 with errno set (stack_trace_map, GPU maps, and blocking-lock
// fallbacks) hit the errno fallback below, which disappears once they migrate.
static uint64_t kernel_map_helper_result(long result)
{
	if (result >= 0)
		return 0;
	if (result != -1)
		return (uint64_t)result;
	return (uint64_t)-(errno != 0 ? errno : EINVAL);
}

// A map helper's first argument is a map fd. The kernel verifier rejects any
// other scalar there; here a value above INT_MAX would be truncated by (int)
// to some unrelated fd (0x100000005 -> 5), so map it to -1, which no map
// handler has, and the helper fails like any other non-map fd.
static inline int map_helper_fd(uint64_t map)
{
	return map > (uint64_t)INT_MAX ? -1 : (int)map;
}

uint64_t bpftime_map_lookup_elem_helper(uint64_t map, uint64_t key, uint64_t,
					uint64_t, uint64_t) noexcept
{
	return (uint64_t)bpftime::shm_holder.global_shared_memory
		.bpf_map_lookup_elem(map_helper_fd(map), (void *)key, false);
}

uint64_t bpftime_map_lookup_percpu_elem_helper(uint64_t map, uint64_t key,
					       uint64_t cpu, uint64_t,
					       uint64_t) noexcept
{
	return (uint64_t)bpftime::shm_holder.global_shared_memory
		.bpf_map_lookup_percpu_elem(map_helper_fd(map), (void *)key,
					    cpu > UINT32_MAX ? UINT32_MAX :
							       (uint32_t)cpu);
}

uint64_t bpftime_map_update_elem_helper(uint64_t map, uint64_t key,
					uint64_t value, uint64_t flags,
					uint64_t) noexcept
{
	return kernel_map_helper_result(
		bpftime::shm_holder.global_shared_memory.bpf_map_update_elem(
			map_helper_fd(map), (void *)key, (void *)value, flags,
			false));
}

uint64_t bpftime_map_delete_elem_helper(uint64_t map, uint64_t key, uint64_t,
					uint64_t, uint64_t) noexcept
{
	return kernel_map_helper_result(
		bpftime::shm_holder.global_shared_memory.bpf_delete_elem(
			map_helper_fd(map), (void *)key, false));
}

uint64_t bpftime_map_push_elem_helper(uint64_t map, uint64_t value,
				      uint64_t flags, uint64_t,
				      uint64_t) noexcept
{
	return kernel_map_helper_result(
		bpftime::shm_holder.global_shared_memory.bpf_map_push_elem(
			map_helper_fd(map), (void *)value, flags, false));
}

uint64_t bpftime_map_pop_elem_helper(uint64_t map, uint64_t value, uint64_t,
				     uint64_t, uint64_t) noexcept
{
	return kernel_map_helper_result(
		bpftime::shm_holder.global_shared_memory.bpf_map_pop_elem(
			map_helper_fd(map), (void *)value, false));
}

uint64_t bpftime_map_peek_elem_helper(uint64_t map, uint64_t value, uint64_t,
				      uint64_t, uint64_t) noexcept
{
	return kernel_map_helper_result(
		bpftime::shm_holder.global_shared_memory.bpf_map_peek_elem(
			map_helper_fd(map), (void *)value, false));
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

uint64_t bpftime_snprintf(uint64_t str, uint64_t size, uint64_t fmt,
			  uint64_t data, uint64_t len) noexcept
{
	return bpftime_rs_snprintf(str, size, fmt, data, len, bpf_probe_read_str);
}

uint64_t bpf_ktime_get_coarse_ns(uint64_t, uint64_t, uint64_t, uint64_t,
				 uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->ktime_ns != 0)
		return ov->ktime_ns;
	struct timespec ts;
#if __APPLE__
	clock_gettime(CLOCK_MONOTONIC, &ts); // or CLOCK_MONOTONIC_RAW
#else
	clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
#endif
	return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

uint64_t bpf_ringbuf_output(uint64_t rb, uint64_t data, uint64_t size,
			    uint64_t flags, uint64_t) noexcept
{
	int fd = (int)rb;
	if (flags & ~(BPF_RB_NO_WAKEUP | BPF_RB_FORCE_WAKEUP))
		return (uint64_t)-EINVAL;
	auto buf = bpftime_ringbuf_reserve(fd, size);
	if (!buf) {
		SPDLOG_ERROR("Failed to reserve when executing ringbuf output");
		return (uint64_t)-1;
	}
	memcpy(buf, (const void *)(uintptr_t)data, size);
	bpftime_ringbuf_submit(fd, buf, false);
	return 0;
}

uint64_t bpf_ringbuf_reserve(uint64_t rb, uint64_t size, uint64_t flags,
			     uint64_t, uint64_t) noexcept
{
	int fd = (int)rb;
	if (flags != 0) {
		SPDLOG_WARN(
			"Currently only supports ringbuf_reserve with flags=0");
	}
	return (uint64_t)(uintptr_t)bpftime_ringbuf_reserve(fd, size);
}

// Both helpers commit the reserved record regardless of flags: as in the
// kernel, BPF_RB_NO_WAKEUP / BPF_RB_FORCE_WAKEUP only steer the consumer
// wakeup, which the polling consumer performs anyway. discard releases the
// slot instead of publishing it.
static inline uint64_t ringbuf_commit(uint64_t data, uint64_t flags,
				      bool discard) noexcept
{
	int32_t *ptr = (int32_t *)(uintptr_t)data;
	(void)flags;
	bpftime_ringbuf_submit(ptr[-1], (void *)(uintptr_t)data, discard);
	return 0;
}

uint64_t bpf_ringbuf_submit(uint64_t data, uint64_t flags, uint64_t, uint64_t,
			    uint64_t) noexcept
{
	return ringbuf_commit(data, flags, false);
}

uint64_t bpf_ringbuf_discard(uint64_t data, uint64_t flags, uint64_t, uint64_t,
			     uint64_t) noexcept
{
	return ringbuf_commit(data, flags, true);
}

uint64_t bpf_ringbuf_query(uint64_t rb, uint64_t flags, uint64_t, uint64_t,
			   uint64_t) noexcept
{
	return bpftime_ringbuf_query(map_helper_fd(rb), flags);
}

uint64_t bpf_perf_event_output(uint64_t ctx, uint64_t map, uint64_t flags,
			       uint64_t data, uint64_t size) noexcept
{
	(void)ctx;
	(void)flags;
	int32_t current_cpu = bpftime_get_perf_output_cpu();
	if (unlikely(current_cpu == -1)) {
		SPDLOG_DEBUG(
			"Unable to get current cpu when running perf event output");
		return (uint64_t)-1;
	}
	// Software perf events write directly into their consumer ring under a
	// non-blocking robust mutex and the consumer polls every slot, so no
	// per-cpu invariant has to be emulated in userspace.
	// Pinning the thread to the current cpu around each output cost three
	// scheduler syscalls (getaffinity + two setaffinity) and forced two
	// migrations per event for no correctness benefit. The cpu index comes
	// from the vDSO via my_sched_getcpu(); a thread migrating between calls
	// only selects a different array slot, which the consumer already
	// enumerates.
	int fd = (int)map;
	// Check map type. userspace perf event array, or shared perf event
	// array?
	bpftime::bpf_map_type map_ty;
	if (int err = bpftime_map_get_info(fd, nullptr, nullptr, &map_ty);
	    err < 0) {
		SPDLOG_ERROR("Unable to query map type of fd {}", fd);
		return (uint64_t)-1;
	}
	if (map_ty == bpftime::bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY) {
		const int32_t *val_ptr =
			(int32_t *)(uintptr_t)bpftime::shm_holder
				.global_shared_memory.bpf_map_lookup_elem(
					fd, &current_cpu, false);
		if (val_ptr == nullptr) {
			SPDLOG_ERROR("Invalid map fd for perf event output: {}",
				     fd);
			return (uint64_t)-1;
		}
		int32_t perf_handler_fd =
			__atomic_load_n(val_ptr, __ATOMIC_ACQUIRE);
		return (uint64_t)bpftime_perf_event_output(
			perf_handler_fd, (const void *)(uintptr_t)data,
			(size_t)size);
	}
#if __linux__
	else if (map_ty == bpftime::bpf_map_type::
				   BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY) {
		return (uint64_t)bpftime_shared_perf_event_output(
			fd, (const void *)(uintptr_t)data, (size_t)size);
	}
#endif
	else {
		SPDLOG_ERROR(
			"Attempting to run perf_output on a non-perf array map");
		return (uint64_t)-1;
	}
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
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (!ring || current_perf_sample_override)
		return false;
	auto af = prog->get_async_flags(
		ring->prog_array_gen.load(std::memory_order_acquire));
	if (!(af & ASYNC_FLAG_CHAIN_OK))
		return false;
	bool trigger = false;
	for (auto mask = ring->match_rule_mask(prog->prog_name(), idx); mask;
	     mask &= mask - 1) {
		auto r = __builtin_ctz(mask);
		auto &hits = bpftime_async_tail_call_hit_slot(r);
		if (hits < 255)
			++hits;
		trigger |= hits >= ring->rules[r].nth;
	}
	return trigger && bpftime_try_offload_async_exec(
				  prog, ctx, size, current_tail_call_depth, af);
#else
	return false;
#endif
}

bool bpftime_try_offload_async_exec(const bpftime_prog *prog, const void *ctx,
				    size_t size, uint8_t depth,
				    uint8_t af) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (!ring || current_perf_sample_override || !prog ||
	    !(af & ASYNC_FLAG_CHAIN_OK))
		return false;
	static __thread bool in_push __attribute__((tls_model("initial-exec")));
	if (in_push || prog->get_prog_fd() < 0 || size > ring->MAX_CTX_BYTES)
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
	slot.has_cookie = current_thread_bpf_cookie.has_value();
	slot.attach_cookie = current_thread_bpf_cookie.value_or(0);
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
		SPDLOG_ERROR("tail call depth limit exceeded");
		return -1;
	}
	auto entry = current_thread_exec_ctx.value_or(exec_context_info{});
	char scratch[64];
	auto size = bpftime_rs_tail_context(ctx, uintptr_t(entry.ptr),
					    entry.size, handler != nullptr);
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
			SPDLOG_ERROR("Failed to run kernel program: {}", err);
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
	current_thread_tail_call_ret = ret;
	return 0;
}

uint64_t bpftime_get_attach_cookie(uint64_t ctx, uint64_t, uint64_t, uint64_t,
				   uint64_t) noexcept
{
	(void)ctx;
	if (auto *signal_ctx = bpftime::attach::current_signal_callback)
		return signal_ctx->cookie.value_or(0);
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->has_cookie)
		return ov->attach_cookie;
	uint64_t cookie;
	if (bpftime_get_current_thread_cookie(&cookie)) {
		SPDLOG_DEBUG("Get cookie: {}", cookie);
		return cookie;
	}
	SPDLOG_DEBUG("Cookie doesn't exist");
	return 0;
}

uint64_t bpftime_get_func_ip(uint64_t, uint64_t, uint64_t, uint64_t,
			     uint64_t) noexcept
{
	if (auto *ctx = bpftime::attach::current_signal_callback)
		return ctx->function_ip;
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->func_ip != 0)
		return ov->func_ip;
	return bpftime::attach::current_thread_attach_func_ip;
}

#if defined(__linux__) && defined(__x86_64__)
using vdso_getcpu_fn = int (*)(unsigned *, unsigned *, void *);
static std::atomic<vdso_getcpu_fn> bpftime_vdso_getcpu{ nullptr };

static void bpftime_init_vdso_getcpu()
{
	// Resolve Linux x86-64 __vdso_getcpu once at helper registration time so
	// the runtime uses the kernel vDSO without binding to getcpu@GLIBC_2.29.
	if (void *vdso = dlopen("linux-vdso.so.1",
				RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD)) {
		void *sym = dlsym(vdso, "__vdso_getcpu");
		bpftime_vdso_getcpu.store(
			reinterpret_cast<vdso_getcpu_fn>(sym),
			std::memory_order_release);
		dlclose(vdso);
	}
}

static uint64_t bpftime_get_numa_node_id(uint64_t, uint64_t, uint64_t,
					 uint64_t, uint64_t) noexcept
{
	unsigned node = 0;
	int rc = -1;
	if (auto fn = bpftime_vdso_getcpu.load(std::memory_order_acquire)) {
		rc = fn(nullptr, &node, nullptr);
	} else {
		rc = static_cast<int>(syscall(SYS_getcpu, nullptr, &node, nullptr));
	}
	if (rc != 0)
		node = 0;
	return node;
}
#endif

uint64_t bpftime_get_smp_processor_id() noexcept
{
	int cpu = my_sched_getcpu();
	if (cpu == -1) {
		SPDLOG_DEBUG("sched_getcpu error");
		return 0; // unlikely
	}
	return (uint64_t)cpu;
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

static attach::base_attach_impl *stack_source()
{
	auto *ctx = ::try_get_global_attach_ctx();
	return ctx ? ctx->get_attach_impl_by_attach_type(6 /* ATTACH_UPROBE */)
			     .value_or(nullptr) : nullptr;
}

// A synthetic tracepoint or syscall context may have no frames. Both helpers
// accept an empty walk without heap allocation inside the host callback.
int64_t bpftime_get_stackid(uint64_t, uint64_t map_raw, uint64_t flags,
			    uint64_t, uint64_t) noexcept
{
	auto *source = (flags & BPF_F_USER_STACK) ? stack_source() : nullptr;
	if (!source)
		return -ENOTSUP;
	attach::stack_walk_data walk;
	source->call_attach_specific_function("generate_stack", &walk);
	if (walk.count > walk.max_frames)
		return -EFAULT;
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
	StackTraceMap h{ impl->max_entries, impl->max_stack_entries, impl->pool_size,
			 impl->max_stack_entries + 1, impl->buckets.data(),
			 impl->slots.data(), &impl->free_head };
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
	auto *source = stack_source();
	if (!source)
		return -ENOTSUP;
	attach::stack_walk_data walk;
	if (!source->call_attach_specific_function("generate_stack", &walk))
		walk.count = 0;
	if (walk.count > walk.max_frames)
		return -EFAULT;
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

bool helper_is_async_signal_safe(unsigned index, void *fn)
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
	static const bool vdso_getcpu_ready = [] {
		bpftime_init_vdso_getcpu();
		return true;
	}();
	(void)vdso_getcpu_ready;
#endif
	static const bpftime_helper_info kernel_helpers[] = {
		{ BPF_FUNC_probe_read, "bpf_probe_read", bpftime_probe_read },
#if defined(__linux__) && defined(__x86_64__)
		{ BPF_FUNC_get_numa_node_id, "bpf_get_numa_node_id", bpftime_get_numa_node_id },
#endif
		{ BPF_FUNC_get_smp_processor_id, "bpf_get_smp_processor_id", bpftime_get_smp_processor_id },
		{ BPF_FUNC_csum_diff, "bpf_csum_diff", bpftime_csum_diff },
		{ BPF_FUNC_xdp_adjust_head, "bpf_xdp_adjust_head", bpftime_xdp_adjust_head },
		{ BPF_FUNC_xdp_adjust_tail, "bpf_xdp_adjust_tail", bpftime_xdp_adjust_tail },
		{ BPF_FUNC_probe_read_kernel, "bpf_probe_read_kernel", bpftime_probe_read },
		{ BPF_FUNC_probe_read_user, "bpf_probe_read_user", bpftime_probe_read },
		{ BPF_FUNC_ktime_get_ns, "bpf_ktime_get_ns", bpftime_ktime_get_ns },
		{ BPF_FUNC_ktime_get_boot_ns, "bpf_ktime_get_boot_ns", bpftime_ktime_get_boot_ns },
		{ BPF_FUNC_ktime_get_tai_ns, "bpf_ktime_get_tai_ns", bpftime_ktime_get_tai_ns },
		{ BPF_FUNC_seq_write, "bpf_seq_write", bpftime_seq_write },
		{ BPF_FUNC_snprintf, "bpf_snprintf", bpftime_snprintf },
		{ BPF_FUNC_trace_printk, "bpf_trace_printk", bpftime_trace_printk },
		{ BPF_FUNC_trace_vprintk, "bpf_trace_vprintk", bpftime_trace_vprintk },
		{ BPF_FUNC_get_prandom_u32, "bpf_get_prandom_u32", bpftime_get_prandom_u32 },
		{ BPF_FUNC_get_current_pid_tgid, "bpf_get_current_pid_tgid", bpftime_get_current_pid_tgid },
#if __linux__
		{ BPF_FUNC_get_current_cgroup_id, "bpf_get_current_cgroup_id", bpftime_get_current_cgroup_id },
#endif
		{ BPF_FUNC_get_ns_current_pid_tgid, "bpf_get_ns_current_pid_tgid", bpftime_get_ns_current_pid_tgid },
		{ BPF_FUNC_get_current_uid_gid, "bpf_get_current_uid_gid", bpf_get_current_uid_gid },
		{ BPF_FUNC_get_current_task, "bpf_get_current_task", bpftime_get_current_task },
		{ BPF_FUNC_get_current_task_btf, "bpf_get_current_task_btf", bpftime_get_current_task },
		{ BPF_FUNC_get_current_comm, "bpf_get_current_comm", bpftime_get_current_comm },
		{ BPF_FUNC_override_return, "bpf_override_return", bpftime_override_return },
		{ BPF_FUNC_strncmp, "bpf_strncmp", bpftime_strncmp },
		{ BPF_FUNC_probe_write_user, "bpf_probe_write_user", bpftime_probe_write_user },
		{ BPF_FUNC_set_retval, "bpf_set_retval", bpftime_set_retval },
		{ BPF_FUNC_probe_read_user_str, "bpf_probe_read_str", bpf_probe_read_str },
		{ BPF_FUNC_probe_read_kernel_str, "bpf_probe_read_kernel_str", bpf_probe_read_str },
		{ BPF_FUNC_probe_read_str, "bpf_probe_str", bpf_probe_read_str },
		{ BPF_FUNC_get_stack, "bpf_get_stack", bpftime_get_stack },
		{ BPF_FUNC_get_stackid, "bpf_get_stackid", bpftime_get_stackid },
		{ BPF_FUNC_ktime_get_coarse_ns, "bpf_ktime_get_coarse_ns", bpf_ktime_get_coarse_ns },
		{ BPF_FUNC_ringbuf_reserve, "bpf_ringbuf_reserve", bpf_ringbuf_reserve },
		{ BPF_FUNC_ringbuf_submit, "bpf_ringbuf_submit", bpf_ringbuf_submit },
		{ BPF_FUNC_ringbuf_discard, "bpf_ringbuf_discard", bpf_ringbuf_discard },
		{ BPF_FUNC_perf_event_output, "bpf_perf_event_output", bpf_perf_event_output },
		{ BPF_FUNC_ringbuf_output, "bpf_ringbuf_output", bpf_ringbuf_output },
		{ BPF_FUNC_ringbuf_query, "bpf_ringbuf_query", bpf_ringbuf_query },
		{ BPF_FUNC_tail_call, "bpf_tail_call", bpftime_tail_call },
		{ BPF_FUNC_get_attach_cookie, "bpf_get_attach_cookie", bpftime_get_attach_cookie },
		{ BPF_FUNC_get_func_ip, "bpf_get_func_ip", bpftime_get_func_ip },
	};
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
