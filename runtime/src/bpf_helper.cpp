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
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif
#ifdef BPFTIME_BUILD_WITH_LIBBPF
#include "bpf/bpf.h"
#include "bpf/btf.h"
#include "bpf/libbpf.h"
#include "bpf/libbpf_common.h"
#endif
#include "bpftime_helper_group.hpp"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#ifdef ENABLE_BPFTIME_VERIFIER
#include "bpftime-verifier.hpp"
#endif

#include "platform_utils.hpp"
#include "spdlog/spdlog.h"
#include <map>
#include <stdio.h>
#include <cctype>
#include <cstring>
#include <cstdlib>
#include <time.h>
#include <unistd.h>
#include <ctime>
#include <sys/stat.h>
#include "bpftime.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_internal.h"
#include <vector>
#include <utility>
#include <bpftime_shm_internal.hpp>
#include <chrono>

#define PATH_MAX 4096

using namespace std;
namespace bpftime
{
thread_local const perf_sample_override *current_perf_sample_override = nullptr;
namespace
{
thread_local std::unordered_map<int, std::unique_ptr<bpftime_prog>>
	*current_test_run_prog_cache = nullptr;
} // namespace

scoped_test_run_prog_cache::scoped_test_run_prog_cache()
	: prev(current_test_run_prog_cache)
{
	current_test_run_prog_cache = &progs;
}

scoped_test_run_prog_cache::~scoped_test_run_prog_cache()
{
	current_test_run_prog_cache = prev;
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

#if __linux__ && defined(ENABLE_PROBE_READ_CHECK)
// Event-scoped read-ahead for fault-safe probe reads.
//
// A user-stack walk issues hundreds of small (8/16 byte) probe reads per
// event; with ENABLE_PROBE_READ_CHECK each one costs a process_vm_readv
// syscall. Frame-pointer chains and CFA slots land on nearby, frequently
// overlapping addresses. This window keeps the bytes fetched by the most
// recent widened read so overlapping and adjacent reads are served by memcpy
// without another syscall.
//
// The window is consulted only while an attach callback runs
// (current_thread_attach_callback_depth is raised by attach_callback_scope
// around frida/syscall callbacks; nested tail-call executions stay inside the
// same event). Outside an event every read keeps its original single-syscall
// path and timing, so standalone helper calls are unchanged. The window holds
// a snapshot of userspace bytes for the lifetime of one event; a same-thread
// probe_write_user invalidates it, and fork resets it. No signal handler, BPF
// instruction, caller-facing API or persistent state is introduced.
//
// Coherence contract (M3): reads inside one event observe a single coherent
// snapshot instead of each read independently fetching current memory. A
// store that does not go through bpf_probe_write_user (another thread, or a
// direct BPF map-pointer write) is therefore only visible from the next event.
// This matches the probe model where the callback runs synchronously on the
// hooked thread and the profiled target code is not running concurrently.
//
// Destination contract (M2): source-address fault isolation is unchanged - a
// bad source still returns -EFAULT via the kernel. A fill lands the requested
// bytes in the destination through the same process_vm_readv, so a bad
// destination returns -EFAULT there too. A window hit writes the destination
// with memcpy: it relies on the BPF verifier's guarantee that the destination
// is a valid, large-enough stack/map buffer. The out-of-event exact-read path
// keeps a fully fault-safe destination. The trap/SIGTRAP
// signal path never opens an attach scope, so this window never activates there
// (bpf_probe_read is also not in the async-signal-safe helper set).
namespace
{
constexpr size_t PROBE_READ_AHEAD_CAP = 512;

struct probe_read_ahead_window {
	const char *base = nullptr;
	size_t len = 0;
	unsigned long long generation = 0;
	uintptr_t prev_addr = 0;
	char storage[PROBE_READ_AHEAD_CAP];
};

// The window lives in static TLS (this runtime is built with
// -ftls-model=initial-exec), so a probe read never allocates: a heap buffer
// would be allocated inside a helper that can run while the host holds its
// malloc lock. A late dlopen() of the agent must fit its TLS into glibc's
// small static-TLS surplus, which is why the window is capped at 512 bytes
// (maintainer decision, DECISIONS.md 2026-11-27).
thread_local probe_read_ahead_window tls_probe_read_ahead;

static inline probe_read_ahead_window *get_probe_read_ahead_window() noexcept
{
	return &tls_probe_read_ahead;
}

inline bool probe_read_ahead_active()
{
	return bpftime::attach::current_thread_attach_callback_depth > 0;
}

inline void probe_read_ahead_invalidate()
{
	if (auto *window = get_probe_read_ahead_window()) {
		window->base = nullptr;
		window->len = 0;
		window->generation = 0;
	}
}
} // namespace
#endif
extern "C" {

#if __linux__ && \
	(defined(ENABLE_PROBE_READ_CHECK) || defined(ENABLE_PROBE_WRITE_CHECK))
static pid_t probe_access_pid = getpid();
static const int probe_access_atfork_status = pthread_atfork(
	nullptr, nullptr, [] {
		probe_access_pid = getpid();
#if defined(ENABLE_PROBE_READ_CHECK) && __linux__
		probe_read_ahead_invalidate();
#endif
	});
#endif

uint64_t bpftime_trace_printk(uint64_t fmt, uint64_t fmt_size, uint64_t p1,
			      uint64_t p2, uint64_t p3) noexcept
{
	(void)fmt_size;
	const char *fmt_str = (const char *)fmt;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	long ret = printf(fmt_str, p1, p2, p3);
#pragma GCC diagnostic pop
	(void)ret;
	return 0;
}

// bpf_trace_vprintk (helper 177): libbpf's bpf_printk() switches to it with
// more than three arguments. As in the kernel, data holds data_len / 8 u64
// arguments, at most 12 (MAX_BPRINTF_VARARGS), the format ends within
// fmt_size, and each conversion is %[0+- ][width] followed by s, c, p or
// [l[l]]d/i/u/x/X with one argument; anything else returns -EINVAL, so printf
// never reads past the twelve values passed below. Returns the bytes printed.
uint64_t bpftime_trace_vprintk(uint64_t fmt, uint64_t fmt_size, uint64_t data,
			       uint64_t data_len) noexcept
{
	const char *f = (const char *)fmt;
	uint64_t a[12] = {};
	if (data_len % 8 || data_len > sizeof(a) || (data_len && !data) ||
	    !f || !memchr(f, 0, fmt_size))
		return -EINVAL;
	if (data_len)
		memcpy(a, (const void *)data, data_len);
	uint64_t num_spec = 0;
	for (const char *p = f; *p; p++) {
		unsigned char c = *p;
		if ((c < 0x20 && (c < '\t' || c > '\r')) || c == 0x7f)
			return -EINVAL;
		if (c != '%')
			continue;
		if (*++p == '%')
			continue;
		if (num_spec++ >= data_len / 8)
			return -EINVAL;
		p += strspn(p, "0+- ");
		if (*p >= '1' && *p <= '9')
			p += strspn(p, "0123456789");
		if (*p == 's' || *p == 'c' || *p == 'p')
			continue;
		p += (*p == 'l') + (*p == 'l' && p[1] == 'l');
		if (!*p || !strchr("diuxX", *p))
			return -EINVAL;
	}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	int ret = printf(f, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
			 a[8], a[9], a[10], a[11]);
#pragma GCC diagnostic pop
	return ret < 0 ? -EIO : ret;
}

uint64_t bpftime_seq_write(uint64_t, uint64_t, uint64_t) noexcept
{
	return -EOPNOTSUPP;
}

long bpftime_strncmp(const char *s1, uint64_t s1_sz, const char *s2) noexcept
{
	return strncmp(s1, s2, s1_sz);
}

#if __linux__
static bool probe_read_perf_override(const bpftime::perf_sample_override *ov,
				     void *dst, const void *src,
				     size_t size) noexcept
{
	const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
	if (ov->stack_data != nullptr && ov->stack_len > 0 &&
	    addr >= ov->stack_rsp && size <= ov->stack_len &&
	    (addr - ov->stack_rsp) <= (ov->stack_len - size)) {
		memcpy(dst, ov->stack_data + (addr - ov->stack_rsp), size);
		return true;
	}
	struct iovec local = { dst, size };
	struct iovec remote = { const_cast<void *>(src), size };
	return syscall(SYS_process_vm_readv, static_cast<long>(ov->pid), &local,
		       1L, &remote, 1L, 0L) == static_cast<ssize_t>(size);
}
#endif

#ifdef ENABLE_PROBE_READ_CHECK
static size_t probe_page_remaining(const void *address);
static bool probe_read_memory(void *dst, const void *src, size_t size)
{
	if (size == 0)
		return true;
#if __APPLE__
	mach_vm_size_t copied = 0;
	return mach_vm_read_overwrite(mach_task_self(), (mach_vm_address_t)src,
				      (mach_vm_size_t)size,
				      (mach_vm_address_t)dst,
				      &copied) == KERN_SUCCESS &&
	       copied == size;
#elif __linux__
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->pid > 0) {
		return probe_read_perf_override(ov, dst, src, size);
	}
	pid_t pid = probe_access_atfork_status == 0 ? probe_access_pid :
							  getpid();
	const auto config = std::atomic_ref(bpftime::probe_read_window_config_snapshot)
				    .load(std::memory_order_relaxed);
	const size_t bytes = std::min<size_t>(
		config ? (config & 8191u) - 1 : 512, PROBE_READ_AHEAD_CAP);
	const size_t pre = config ? config >> 13 : 64;
	if (auto *window = get_probe_read_ahead_window();
	    probe_read_ahead_active() && bytes > 0 && window != nullptr) {
		uintptr_t addr = reinterpret_cast<uintptr_t>(src);
		uintptr_t base = reinterpret_cast<uintptr_t>(window->base);
		const auto generation = bpftime::attach::current_thread_attach_event_generation;
		const bool backward = pre && window->generation == generation &&
				      addr < window->prev_addr;
		if (window->generation != generation)
			window->base = nullptr;
		window->prev_addr = addr;
		window->generation = generation;
		if (window->base != nullptr &&
		    addr >= base && addr - base <= window->len &&
		    size <= window->len - (addr - base)) {
			memcpy(dst, window->storage + (addr - base), size);
			return true;
		}
		// Only reads no larger than the configured window (capped at
		// PROBE_READ_AHEAD_CAP = 512 bytes) are widened, and the widened
		// fetch is clamped to the current 4 KiB page; larger reads take the
		// exact path below.
		const size_t offset = addr & 4095u;
		if (size <= bytes && size <= 4096 - offset) {
			const size_t behind = std::min({ backward ? bytes - pre : pre,
						       offset, bytes - size });
			const uintptr_t start = addr - behind;
			const size_t fetch = std::min(bytes, 4096 - (offset - behind));
			// The kernel lands the requested bytes in dst itself, so
			// an invalid dst makes the read short (-EFAULT) instead of
			// faulting in a memcpy; they are then copied into the
			// window so it stays complete.
			struct iovec wide_local[3] = {
				{ window->storage, behind },
				{ dst, size },
				{ window->storage + behind + size,
				  fetch - behind - size },
			};
			struct iovec wide_remote = { reinterpret_cast<void *>(start),
						    fetch };
			ssize_t got = syscall(SYS_process_vm_readv,
					      static_cast<long>(pid),
					      wide_local, 3L, &wide_remote, 1L,
					      0L);
			if (got >= (ssize_t)(behind + size)) {
				window->base = reinterpret_cast<const char *>(start);
				window->len = (size_t)got;
				memcpy(window->storage + behind, dst, size);
				return true;
			}
			window->base = nullptr;
			return false;
		} else {
			window->base = nullptr;
		}
	}
	struct iovec local = { dst, size };
	struct iovec remote = { const_cast<void *>(src), size };
	return syscall(SYS_process_vm_readv, static_cast<long>(pid), &local, 1L,
		       &remote, 1L, 0L) == (ssize_t)size;
#else
#error "Probe memory checks are unsupported on this platform"
#endif
}
#endif

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
// Per-thread backing of the synthetic task_struct window; served via probe read.
static __thread const void *bpftime_current_synthetic_task_base
	__attribute__((tls_model("initial-exec"))) = nullptr;
static __thread size_t bpftime_current_synthetic_task_size
	__attribute__((tls_model("initial-exec"))) = 0;

// Serves synthetic kernel reads: 0 served, -EFAULT boundary cross, 1 host path.
static int64_t
synthetic_kernel_probe_read(void *dst, uintptr_t addr, size_t size) noexcept
{
	if (addr == bpftime::SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR ||
	    addr == bpftime::SYNTHETIC_ARM64_TLS_SET_ADDR) {
		if (size > 128)
			return -EFAULT;
		auto *out = static_cast<uint8_t *>(dst);
		const uint32_t off = static_cast<uint32_t>(bpftime_get_current_task_tpbase_offset());
#if defined(__x86_64__)
		constexpr size_t stub_len = 7; // mov %rsi, offset(%rdi)
		if (size >= stub_len) {
			out[0] = 0x48;
			out[1] = 0x89;
			out[2] = 0xb7;
			memcpy(out + 3, &off, sizeof(off));
		} else {
			// A sub-stub read returns just the requested prefix.
			const uint8_t stub[stub_len] = {
				0x48, 0x89, 0xb7,
				static_cast<uint8_t>(off),
				static_cast<uint8_t>(off >> 8),
				static_cast<uint8_t>(off >> 16),
				static_cast<uint8_t>(off >> 24)
			};
			memcpy(out, stub, size);
		}
#else
		constexpr size_t stub_len = 4; // ldr x0, [x0, #offset]
		const uint32_t insn = 0xf9400000U | (((off / 8U) & 0xfffU) << 10);
		memcpy(out, &insn, size < stub_len ? size : stub_len);
#endif
		if (size > stub_len)
			memset(out + stub_len, 0, size - stub_len);
		return 0;
	}
	const uintptr_t task = bpftime::SYNTHETIC_CURRENT_TASK_ADDR;
	const uintptr_t stack_end = bpftime::SYNTHETIC_TASK_STACK_ADDR +
				    bpftime::SYNTHETIC_CURRENT_TASK_SIZE;
	if (addr < task || addr >= stack_end)
		return 1;
	if (addr < bpftime::SYNTHETIC_TASK_STACK_ADDR) {
		const size_t off = addr - task;
		if (bpftime_current_synthetic_task_base == nullptr ||
		    size > bpftime_current_synthetic_task_size ||
		    off > bpftime_current_synthetic_task_size - size)
			return -EFAULT;
		memcpy(dst,
		       static_cast<const uint8_t *>(
			       bpftime_current_synthetic_task_base) +
			       off,
		       size);
	} else {
		const size_t off =
			addr - bpftime::SYNTHETIC_TASK_STACK_ADDR;
		if (size >
		    bpftime::SYNTHETIC_CURRENT_TASK_SIZE - off)
			return -EFAULT;
		memset(dst, 0, size);
	}
	return 0;
}

// *_str over the synthetic windows, never dereferencing them: length with the
// NUL (truncated to size), or -EFAULT with dst zeroed when the string leaves
// them. 0 (never a valid length) when addr is not synthetic.
static int64_t synthetic_kernel_probe_read_str(char *dst, uintptr_t addr,
					       size_t size) noexcept
{
	for (size_t i = 0; i < size; i++) {
		const int64_t served =
			synthetic_kernel_probe_read(dst + i, addr + i, 1);
		if (served == 1 && i == 0)
			return 0;
		if (served != 0) {
			memset(dst, 0, size);
			return -EFAULT;
		}
		if (dst[i] == '\0')
			return (int64_t)i + 1;
	}
	dst[size - 1] = '\0';
	return (int64_t)size;
}
#endif

int64_t bpftime_probe_read(uint64_t dst, int64_t size, uint64_t ptr, uint64_t,
			   uint64_t) noexcept
{
	if (unlikely(size < 0)) {
		SPDLOG_ERROR("Invalid size: {}", size);
		return -EFAULT;
	}
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	// Synthetic canonical addresses are never host-mapped; serve first.
	if (int64_t served = synthetic_kernel_probe_read(
		    (void *)dst, static_cast<uintptr_t>(ptr),
		    static_cast<size_t>(size));
	    served != 1)
		return served;
#endif
#ifdef ENABLE_PROBE_READ_CHECK
	return probe_read_memory((void *)dst, (void *)ptr, (size_t)size) ?
		       0 :
		       -EFAULT;
#else
#if __linux__
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->pid > 0) {
		return probe_read_perf_override(ov, (void *)dst,
						(const void *)(uintptr_t)ptr,
						static_cast<size_t>(size)) ?
			       0 :
			       -EFAULT;
	}
#endif
	memcpy((void *)dst, (void *)ptr, (size_t)size);
	return 0;
#endif
}

#if defined(ENABLE_PROBE_WRITE_CHECK) || defined(ENABLE_PROBE_READ_CHECK)
static bool probe_write_memory(void *dst, const void *src, size_t size)
{
	if (size == 0)
		return true;
	// Read-window invalidation is owned by bpftime_probe_write_user() so it
	// applies to both the fault-safe and raw-memcpy write branches.
#if __APPLE__
	mach_vm_size_t copied = 0;
	return mach_vm_read_overwrite(mach_task_self(), (mach_vm_address_t)src,
				      (mach_vm_size_t)size,
				      (mach_vm_address_t)dst,
				      &copied) == KERN_SUCCESS &&
	       copied == size;
#elif __linux__
	struct iovec local = { const_cast<void *>(src), size };
	struct iovec remote = { dst, size };
	return syscall(SYS_process_vm_writev,
		       static_cast<long>(probe_access_atfork_status == 0 ?
						 probe_access_pid :
						 getpid()),
		       &local, 1L, &remote, 1L, 0L) == (ssize_t)size;
#else
#error "Probe memory checks are unsupported on this platform"
#endif
}
#endif

int64_t bpftime_probe_write_user(uint64_t dst, uint64_t src, int64_t len,
				 uint64_t, uint64_t) noexcept
{
	if (unlikely(bpftime::current_perf_sample_override != nullptr)) {
		return -EPERM;
	}
	if (unlikely(len < 0)) {
		SPDLOG_ERROR("Invalid len: {}", len);
		return -EFAULT;
	}
#if defined(ENABLE_PROBE_READ_CHECK) && __linux__
	// A same-thread write can change bytes the read-ahead window holds.
	// Do this before the write-check branch so a raw memcpy write (write
	// checking disabled) still cannot make a later read return stale data.
	probe_read_ahead_invalidate();
#endif
#ifdef ENABLE_PROBE_WRITE_CHECK
	return probe_write_memory((void *)dst, (void *)src, (size_t)len) ?
		       0 :
		       -EFAULT;
#else
	memcpy((void *)dst, (void *)src, (size_t)len);
	return 0;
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
static std::atomic<uint64_t> bpftime_prng_seed_seq{ 1 };

static inline uint64_t bpftime_splitmix64(uint64_t z) noexcept
{
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

// Pure userspace seeding (zero active syscalls):
// combines vDSO CLOCK_MONOTONIC, hardware cycle/virtual counter, TLS/stack ASLR
// addresses, and a monotonic per-seed sequence counter through SplitMix64.
static uint64_t bpftime_prng_seed_userspace() noexcept
{
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);

	uint64_t hw = 0;
#if defined(__x86_64__)
	uint32_t lo = 0, hi = 0;
	__asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
	hw = (static_cast<uint64_t>(hi) << 32) | lo;
#elif defined(__aarch64__)
	__asm__ volatile("mrs %0, cntvct_el0" : "=r"(hw));
#endif
	uint64_t z = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
		     static_cast<uint64_t>(ts.tv_nsec);
	z ^= bpftime_splitmix64(hw ^ reinterpret_cast<uintptr_t>(&bpftime_prng_state));
	z ^= bpftime_splitmix64(
		reinterpret_cast<uintptr_t>(&ts) ^
		bpftime_prng_seed_seq.fetch_add(0x9E3779B97F4A7C15ULL,
						std::memory_order_relaxed));
	z = bpftime_splitmix64(z);
	return z != 0 ? z : 0x9E3779B97F4A7C15ULL;
}

uint64_t bpftime_get_prandom_u32() noexcept
{
	uint64_t s = bpftime_prng_state;
	if (__builtin_expect(s == 0, 0))
		s = bpftime_prng_seed_userspace();
	s ^= s >> 12;
	s ^= s << 25;
	s ^= s >> 27;
	bpftime_prng_state = s;
	return static_cast<uint32_t>(s * 0x2545F4914F6CDD1DULL);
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

#if __linux__
// Keep the optional procfs pathname off the default identity path's stack.
static __attribute__((noinline)) int
read_host_nspid(const char *procfs, const char *entry, int fallback)
{
	char path[PATH_MAX];
	int length = snprintf(path, sizeof(path), "%s/%s/status", procfs, entry);
	if (length < 0 || static_cast<size_t>(length) >= sizeof(path))
		return fallback;
	FILE *file = fopen(path, "re");
	if (file == nullptr)
		return fallback;
	char *line = nullptr;
	size_t capacity = 0;
	int result = fallback;
	// The Groups line can be arbitrarily long and precedes NSpid in procfs.
	// getline also avoids accepting a PID truncated at a read boundary.
	while (getline(&line, &capacity, file) >= 0) {
		if (strncmp(line, "NSpid:", 6) != 0)
			continue;
		char *end = nullptr;
		errno = 0;
		long value = strtol(line + 6, &end, 10);
		if (errno == 0 && end != line + 6 && value > 0 &&
		    value <= INT32_MAX && (*end == ' ' || *end == '\t' ||
					  *end == '\n' || *end == '\0'))
			result = static_cast<int>(value);
		break;
	}
	free(line);
	fclose(file);
	return result;
}
static int get_host_nspid(const char *procfs, const char *entry, int fallback)
{
	if (procfs == nullptr || procfs[0] == '\0')
		return fallback;
	return read_host_nspid(procfs, entry, fallback);
}
static thread_local uint64_t bpftime_cached_host_identity = 0;
#endif

// bpf_get_current_pid_tgid caches the identity so it does not pay a syscall on
// every call. The cache cannot be function-local: a forked child inherits the
// parent's cached values, and would report the parent's pid and tid. These live
// at file scope so the fork handler can refresh them in the child.
static pid_t bpftime_cached_tgid = getpid();
#if __linux__
static thread_local int bpftime_cached_tid = -1;
// State 0 = unresolved, 1 = publishing, 2 = ready. Keep state separate
// so every uint64_t id, including a failed lookup's zero, can be cached.
static std::atomic<uint64_t> bpftime_cached_cgroup_id{ 0 };
static std::atomic<uint8_t> bpftime_cgroup_cache_state{ 0 };
#elif __APPLE__
static thread_local uint64_t bpftime_cached_tid = UINT64_MAX;
#endif

#if __linux__
constexpr uint64_t BPFTIME_PIDNS_INO_UNAVAILABLE = UINT64_MAX;
// This process's PID namespace as stat(2) reports /proc/self/ns/pid, filled by
// the first bpf_get_ns_current_pid_tgid call (or BPFTIME_PIDNS_INO_UNAVAILABLE
// if /proc/self/ns/pid is unavailable, so failed lookups are not retried).
static std::atomic<uint64_t> bpftime_cached_pidns_dev{ 0 };
static std::atomic<uint64_t> bpftime_cached_pidns_ino{ 0 };
#endif

static void bpftime_refresh_cached_identity_in_child()
{
	bpftime_cached_tgid = getpid();
#if __linux__
	// A child forked after unshare(CLONE_NEWPID) lives in the new namespace.
	bpftime_cached_pidns_ino.store(0, std::memory_order_relaxed);
#endif
	bpftime_prng_state = 0;
	// tid is meaningless in the child; the next helper call refills it.
#if __linux__
	bpftime_cached_tid = -1;
	// A cgroup migration across fork must be observed, so the child
	// re-reads instead of inheriting the parent's snapshot.
	bpftime_cgroup_cache_state.store(0, std::memory_order_relaxed);
#elif __APPLE__
	bpftime_cached_tid = UINT64_MAX;
#endif
}

static const int bpftime_identity_atfork_status = pthread_atfork(
	nullptr, nullptr, bpftime_refresh_cached_identity_in_child);

#if __linux__
// cgroup v2 only: reads the unified-hierarchy `0::` line of
// /proc/self/cgroup. A host whose first matching line is not `0::` (mixed
// v1, or a container runtime remapping) has no v2 id to report and fails
// open with 0.
static __attribute__((noinline)) uint64_t read_current_cgroup_id()
{
	char groups[PATH_MAX + 4];
	int fd = open("/proc/self/cgroup", O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return 0;
	// Leave one byte for the terminator. A file that fills the rest is
	// treated as truncated and fails open with 0.
	size_t used = 0;
	while (used < sizeof(groups) - 1) {
		ssize_t count =
			read(fd, groups + used, sizeof(groups) - 1 - used);
		if (count < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (count == 0)
			break;
		used += count;
	}
	close(fd);
	if (used == 0 || used == sizeof(groups) - 1)
		return 0;
	groups[used] = '\0';
	for (char *line = groups, *next; line && *line; line = next) {
		next = strchr(line, '\n');
		if (next)
			*next++ = '\0';
		if (strncmp(line, "0::/", 4) != 0)
			continue;
		constexpr char root[] = "/sys/fs/cgroup";
		const size_t length = strlen(line + 3);
		if (sizeof(root) + length > sizeof(groups))
			return 0;
		memmove(groups + sizeof(root) - 1, line + 3, length + 1);
		memcpy(groups, root, sizeof(root) - 1);
		struct stat st {};
		if (stat(groups, &st) == 0 && S_ISDIR(st.st_mode))
			return st.st_ino;
		break;
	}
	return 0;
}

static uint64_t bpftime_get_current_cgroup_id(uint64_t, uint64_t, uint64_t,
					    uint64_t, uint64_t) noexcept
{
	if (bpftime_identity_atfork_status != 0)
		return 0;
	if (bpftime_cgroup_cache_state.load(std::memory_order_acquire) != 2) {
		uint64_t id = read_current_cgroup_id();
		uint8_t expected = 0;
		if (bpftime_cgroup_cache_state.compare_exchange_strong(
			    expected, 1, std::memory_order_acq_rel,
			    std::memory_order_acquire)) {
			bpftime_cached_cgroup_id.store(id, std::memory_order_relaxed);
			bpftime_cgroup_cache_state.store(2, std::memory_order_release);
		} else if (expected == 2) {
			id = bpftime_cached_cgroup_id.load(std::memory_order_relaxed);
		}
		// If another caller is still publishing, use our own cold lookup
		// rather than wait or read an ID that has not been published yet.
		return id;
	}
	return bpftime_cached_cgroup_id.load(std::memory_order_relaxed);
}
#endif

uint64_t bpftime_get_current_pid_tgid(uint64_t, uint64_t, uint64_t, uint64_t,
				      uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->pid > 0) {
		return (static_cast<uint64_t>(static_cast<uint32_t>(ov->pid))
			<< 32) |
		       static_cast<uint32_t>(ov->tid);
	}
	// If registering the fork handler failed, the cache is still the
	// parent's after a fork, so read the identity directly. The probe
	// access cache above falls back the same way. This exceptional path
	// also recomputes procfs translation on each call.
	if (bpftime_identity_atfork_status != 0) {
#if __linux__
		const char *procfs =
			bpftime::get_agent_bootstrap_config().host_procfs;
		return (uint64_t(get_host_nspid(procfs, "self", getpid())) << 32) |
		       uint32_t(get_host_nspid(procfs, "thread-self",
					      syscall(SYS_gettid)));
#elif __APPLE__
		uint64_t tid = 0;
		pthread_threadid_np(NULL, &tid);
		return ((uint64_t)getpid() << 32) | tid;
#endif
	}
#if __linux__
	if (bpftime_cached_tid == -1) {
		bpftime_cached_tid = static_cast<int>(syscall(SYS_gettid));
		const char *procfs =
			bpftime::get_agent_bootstrap_config().host_procfs;
		bpftime_cached_host_identity =
			(uint64_t(get_host_nspid(procfs, "self", bpftime_cached_tgid)) << 32) |
			uint32_t(get_host_nspid(procfs, "thread-self", bpftime_cached_tid));
	}
#elif __APPLE__
	if (bpftime_cached_tid == UINT64_MAX) {
		pthread_threadid_np(NULL, &bpftime_cached_tid);
	}
#endif
#if __linux__
	return bpftime_cached_host_identity;
#else
	return ((uint64_t)bpftime_cached_tgid << 32) | bpftime_cached_tid;
#endif
}

// bpf_get_ns_current_pid_tgid(dev, ino, nsdata, size) reports the calling pid
// and tgid as seen in the PID namespace identified by (dev, ino). bpftime runs
// inside the traced process, so it answers for that process's own namespace;
// any other (dev, ino) fails with -EINVAL and zeroes nsdata, as the kernel does
// on a namespace mismatch. The namespace is read once per process.
uint64_t bpftime_get_ns_current_pid_tgid(uint64_t dev, uint64_t ino,
					 uint64_t nsdata, uint64_t size,
					 uint64_t) noexcept
{
	struct pidns_info {
		uint32_t pid;
		uint32_t tgid;
	};
	auto *info = reinterpret_cast<pidns_info *>((uintptr_t)nsdata);
	if (info == nullptr)
		return (uint64_t)(int64_t)-EINVAL;
	if (size != sizeof(pidns_info)) {
		memset(info, 0, size);
		return (uint64_t)(int64_t)-EINVAL;
	}
#if __linux__
	uint64_t ns_ino =
		bpftime_cached_pidns_ino.load(std::memory_order_acquire);
	if (ns_ino == 0) {
		struct stat st {};
		if (stat("/proc/self/ns/pid", &st) == 0 && st.st_ino != 0 &&
		    (uint64_t)st.st_ino != BPFTIME_PIDNS_INO_UNAVAILABLE) {
			bpftime_cached_pidns_dev.store(
				st.st_dev, std::memory_order_relaxed);
			ns_ino = st.st_ino;
		} else {
			ns_ino = BPFTIME_PIDNS_INO_UNAVAILABLE;
		}
		bpftime_cached_pidns_ino.store(ns_ino,
					       std::memory_order_release);
	}
	if (ns_ino == BPFTIME_PIDNS_INO_UNAVAILABLE || ino != ns_ino ||
	    dev != bpftime_cached_pidns_dev.load(std::memory_order_relaxed)) {
		memset(info, 0, sizeof(*info));
		return (uint64_t)(int64_t)-EINVAL;
	}
	// The namespace-local ids are the cached getpid()/gettid() values (the
	// BPFTIME_HOST_PROCFS translation belongs to bpf_get_current_pid_tgid);
	// this call fills the thread's cache.
	(void)bpftime_get_current_pid_tgid(0, 0, 0, 0, 0);
	if (bpftime_identity_atfork_status != 0) {
		info->tgid = (uint32_t)getpid();
		info->pid = (uint32_t)syscall(SYS_gettid);
		return 0;
	}
	info->tgid = (uint32_t)bpftime_cached_tgid;
	info->pid = (uint32_t)bpftime_cached_tid;
	return 0;
#else
	memset(info, 0, sizeof(*info));
	return (uint64_t)(int64_t)-EOPNOTSUPP;
#endif
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__)) && \
	defined(BPFTIME_BUILD_WITH_LIBBPF)
// Byte offset of member `name` in struct/union `type_id`, looking through
// anonymous members. On success *member_type is the member's resolved type.
// Read the BTF UAPI fields directly instead of libbpf's static inline
// accessors in bpf/btf.h: those calls make GCC record the ExternalProject
// build-tree header (build/libbpf/bpf/btf.h) in this TU's gcno, while the
// integrated-test jobs only receive the gcno/gcda artifacts; lcov 2.x then
// aborts coverage capture because the header is absent there.
static long btf_member_offset(const struct btf *btf, int type_id,
			      const char *name, int *member_type)
{
	const struct btf_type *type = btf__type_by_id(btf, type_id);
	if (type == nullptr ||
	    (BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT &&
	     BTF_INFO_KIND(type->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *member =
		(const struct btf_member *)(type + 1);
	const uint32_t member_count = BTF_INFO_VLEN(type->info);
	for (uint32_t i = 0; i < member_count; i++, member++) {
		const uint32_t bit_offset =
			BTF_INFO_KFLAG(type->info) ?
				BTF_MEMBER_BIT_OFFSET(member->offset) :
				member->offset;
		const long offset = (long)(bit_offset / 8);
		const int resolved = btf__resolve_type(btf, member->type);
		const char *member_name =
			btf__name_by_offset(btf, member->name_off);
		if (member_name != nullptr && member_name[0] != '\0') {
			if (strcmp(member_name, name) != 0)
				continue;
			*member_type = resolved;
			return offset;
		}
		const long inner =
			btf_member_offset(btf, resolved, name, member_type);
		if (inner >= 0)
			return offset + inner;
	}
	return -1;
}
#endif

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
struct task_struct_layout {
	size_t size = 64 * 1024;
	long tpbase = -1;
	long stack = -1;
	long pid = -1;
	long tgid = -1;
};
// Kernel BTF may hold several task_struct structs (empty forwards on 5.4
// kernels), so scan every non-empty candidate instead of a name lookup.
static const task_struct_layout &resolve_task_layout()
{
	static const task_struct_layout layout = []() {
		task_struct_layout result;
#ifdef BPFTIME_BUILD_WITH_LIBBPF
		struct btf *btf = btf__parse_raw("/sys/kernel/btf/vmlinux");
		if (btf != nullptr && libbpf_get_error(btf) == 0) {
#if defined(__x86_64__)
			const char *path[] = { "thread", "fsbase" };
#else
			const char *path[] = { "thread", "uw", "tp_value" };
#endif
			for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
				const struct btf_type *type =
					btf__type_by_id(btf, id);
				if (type == nullptr ||
				    BTF_INFO_KIND(type->info) !=
					    BTF_KIND_STRUCT ||
				    BTF_INFO_VLEN(type->info) == 0)
					continue;
				const char *name =
					btf__name_by_offset(btf, type->name_off);
				if (name == nullptr ||
				    strcmp(name, "task_struct") != 0)
					continue;
				int64_t size = btf__resolve_size(btf, (int)id);
				if (size >= (int64_t)sizeof(void *))
					result.size = (size_t)size;
				result.pid = result.tgid = -1;
				for (auto field :
				     { std::pair{ "pid", &result.pid },
				       std::pair{ "tgid", &result.tgid } }) {
					int member_type = 0;
					long offset =
						btf_member_offset(btf, id,
								  field.first,
								  &member_type);
					if (offset >= 0 &&
					    size_t(offset) <=
						    result.size -
							    sizeof(uint32_t) &&
					    btf__resolve_size(btf,
							      member_type) ==
						    sizeof(uint32_t))
						*field.second = offset;
				}
				// task_struct.stack: entry-stack base pointer.
				int stack_type = 0;
				const long stack_offset =
					btf_member_offset(btf, id, "stack",
							  &stack_type);
				if (stack_offset >= 0 &&
				    size_t(stack_offset) <=
					    result.size - sizeof(void *) &&
				    btf__resolve_size(btf, stack_type) ==
					    (int64_t)sizeof(void *))
					result.stack = stack_offset;
				long offset = 0;
				int type_id = (int)id;
				for (const char *member : path) {
					long m = btf_member_offset(
						btf, type_id, member,
						&type_id);
					if (m < 0) {
						offset = -1;
						break;
					}
					offset += m;
				}
				result.tpbase = offset;
				if (offset >= 0)
					break;
			}
			btf__free(btf);
		}
#endif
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

// Fallback entry-stack slot, clear of the no-BTF thread-pointer slots.
long bpftime_get_current_task_stack_offset() noexcept
{
	const long offset = resolve_task_layout().stack;
	return offset >= 0 ? offset : 0x1000;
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
	const long stack_slot = bpftime_get_current_task_stack_offset();
	if (static_cast<size_t>(stack_slot) <= task_storage_size - sizeof(void *)) {
		const uint64_t stack_base = bpftime::SYNTHETIC_TASK_STACK_ADDR;
		memcpy(task + stack_slot, &stack_base, sizeof(stack_base));
	}
	return bpftime::SYNTHETIC_CURRENT_TASK_ADDR;
#else
	return 0;
#endif
}

// BTF task pointers are loaded directly by programs, so return the host-mapped
// backing of the synthetic task window instead of its unmapped address.
uint64_t bpftime_get_current_task_btf(uint64_t, uint64_t, uint64_t, uint64_t,
				      uint64_t) noexcept
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	if (bpftime_get_current_task(0, 0, 0, 0, 0) == 0)
		return 0;
	return (uint64_t)(uintptr_t)bpftime_current_synthetic_task_base;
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
void bpftime_copy_comm(char *buf, size_t size, const char *comm)
{
	if (size == 0)
		return;
	strncpy(buf, comm, size);
	buf[size - 1] = '\0';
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
namespace
{
struct current_comm_cache {
	pthread_once_t once = PTHREAD_ONCE_INIT;
	char basename[PATH_MAX] = {};
	bool valid = false;
};

current_comm_cache &get_current_comm_cache()
{
	// constinit turns the BSS/no-dynamic-init requirement above into a
	// compile-time guarantee: no guard variable and no atexit registration.
	constinit static current_comm_cache cache;
	return cache;
}

void initialize_current_comm_cache()
{
	auto &cache = get_current_comm_cache();
	// pthread_once owns this storage until the name is published.
	char *path = cache.basename;
	auto len = readlink("/proc/self/exe", path, sizeof(cache.basename) - 1);
	if (len == -1)
		return;
	path[len] = '\0';
	const char *filename = path;
	for (decltype(len) index = 0; index < len; ++index) {
		if (path[index] == '/')
			filename = path + index + 1;
	}
	memmove(cache.basename, filename, len - (filename - path) + 1);
	cache.valid = true;
}

void reset_current_comm_cache_in_child()
{
	// The child has a single thread, so re-arming the once control word
	// cannot race with a waiter.
	auto &cache = get_current_comm_cache();
	cache.once = PTHREAD_ONCE_INIT;
	cache.valid = false;
}

const int current_comm_atfork_status =
	pthread_atfork(nullptr, nullptr, reset_current_comm_cache_in_child);
} // namespace
#endif

static __attribute__((noinline)) uint64_t
read_current_comm_fallback(uint64_t buf, uint64_t size)
{
	// This helper can run from an allocation callback (for example an
	// uprobe on malloc/mmap) while libc already holds an allocator lock.
	// A lazily initialized std::string takes the heap on its first long
	// value, which re-enters the allocator and can self-deadlock. The
	// fallback path resolves the name into a stack buffer without heap.
	char strbuf[PATH_MAX];
	auto len = readlink("/proc/self/exe", strbuf, std::size(strbuf) - 1);
	if (len == -1)
		return 1;
	strbuf[len] = 0;
	const char *filename = strbuf;
	for (decltype(len) index = 0; index < len; ++index) {
		if (strbuf[index] == '/')
			filename = strbuf + index + 1;
	}
	bpftime_copy_comm((char *)(uintptr_t)buf, (size_t)size, filename);
	return 0;
}

uint64_t bpftime_get_current_comm(uint64_t buf, uint64_t size, uint64_t,
				  uint64_t, uint64_t) noexcept
{
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->comm != nullptr) {
		bpftime_copy_comm((char *)(uintptr_t)buf, (size_t)size,
				  ov->comm);
		return 0;
	}
#if __linux__
	// If the fork handler could not be registered, a forked child might keep
	// an in-progress once word, so bypass the cache and resolve every call
	// directly, exactly as #723 did.
	if (current_comm_atfork_status == 0) {
		auto &cache = get_current_comm_cache();
		pthread_once(&cache.once, initialize_current_comm_cache);
		if (cache.valid) {
			bpftime_copy_comm((char *)(uintptr_t)buf, (size_t)size,
					  cache.basename);
			return 0;
		}
	}
	// First resolution failed (for example /proc unavailable), or the atfork
	// handler registration failed: keep the historical per-call retry and
	// its return code.
#endif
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

#ifdef ENABLE_PROBE_READ_CHECK
static size_t probe_page_remaining(const void *address)
{
	static const size_t page_size = []() {
		long result = sysconf(_SC_PAGESIZE);
		return result > 0 ? (size_t)result : (size_t)4096;
	}();
	return page_size - ((uintptr_t)address % page_size);
}

static void clear_probe_memory(void *dst, size_t size)
{
	static const char zeros[256] = {};
	auto output = (char *)dst;
	while (size > 0) {
		size_t chunk_size = std::min(size, sizeof(zeros));
		if (!probe_write_memory(output, zeros, chunk_size))
			return;
		output += chunk_size;
		size -= chunk_size;
	}
}
#endif

int64_t bpf_probe_read_str(uint64_t buf, uint64_t bufsz, uint64_t ptr, uint64_t,
			   uint64_t) noexcept
{
	if (bufsz == 0)
		return 0;

	auto dst = (char *)(uintptr_t)buf;
	auto src = (const char *)(uintptr_t)ptr;
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	if (int64_t served = synthetic_kernel_probe_read_str(
		    dst, static_cast<uintptr_t>(ptr), (size_t)bufsz);
	    served != 0)
		return served;
#endif
#ifndef ENABLE_PROBE_READ_CHECK
#if __linux__
	if (const auto *ov = bpftime::current_perf_sample_override;
	    ov != nullptr && ov->pid > 0) {
		size_t copied = 0;
		while (copied < (size_t)bufsz) {
			size_t chunk = std::min<size_t>(
				256, (size_t)bufsz - copied);
			const uintptr_t addr =
				static_cast<uintptr_t>(ptr) + copied;
			const size_t page_rem = 4096 - (addr & 4095u);
			chunk = std::min(chunk, page_rem);
			if (bpftime_probe_read(
				    reinterpret_cast<uint64_t>(dst + copied),
				    static_cast<int64_t>(chunk),
				    static_cast<uint64_t>(addr), 0, 0) != 0) {
				memset(dst, 0, (size_t)bufsz);
				return -EFAULT;
			}
			if (auto *nul = static_cast<char *>(
				    memchr(dst + copied, '\0', chunk));
			    nul != nullptr) {
				return static_cast<int64_t>((nul - dst) + 1);
			}
			copied += chunk;
		}
		dst[(size_t)bufsz - 1] = '\0';
		return static_cast<int64_t>(bufsz);
	}
#endif
	for (size_t i = 0; i < (size_t)bufsz; i++) {
		if (src[i] == '\0') {
			dst[i] = '\0';
			return (int64_t)i + 1;
		}
		if (i == (size_t)bufsz - 1) {
			dst[i] = '\0';
			return (int64_t)bufsz;
		}
		dst[i] = src[i];
	}
	return (int64_t)bufsz;
#else
	char scratch[256];
	size_t copied = 0;
	while (copied < (size_t)bufsz) {
		size_t chunk_size =
			std::min(sizeof(scratch), (size_t)bufsz - copied);
		chunk_size = std::min(chunk_size,
				      probe_page_remaining(src + copied));
		if (!probe_read_memory(scratch, src + copied, chunk_size)) {
			clear_probe_memory(dst, (size_t)bufsz);
			return -EFAULT;
		}

		auto terminator = (char *)memchr(scratch, '\0', chunk_size);
		bool complete = terminator != nullptr;
		if (complete) {
			chunk_size = (size_t)(terminator - scratch) + 1;
		} else if (chunk_size == (size_t)bufsz - copied) {
			scratch[chunk_size - 1] = '\0';
			complete = true;
		}

		if (!probe_write_memory(dst + copied, scratch, chunk_size))
			return -EFAULT;
		copied += chunk_size;
		if (complete)
			return (int64_t)copied;
	}
	return (int64_t)copied;
#endif
}

// bpf_snprintf (helper 165) formats into str as the kernel helper does. data
// holds data_len / 8 u64 arguments, at most 12 (MAX_BPRINTF_VARARGS); each
// conversion is %[0+- ][width] followed by s, c, p or [l[l]]d/i/u/x/X with
// one argument, and anything else returns -EINVAL. A %s string is copied
// with bpf_probe_read_str into a 512-byte scratch buffer shared by all %s
// arguments (-ENOSPC once it is full); an unreadable one prints as an empty
// string, as in the kernel. Returns the length of the whole formatted string
// including its NUL, also when str_size truncated it.
uint64_t bpftime_snprintf(uint64_t str, uint64_t str_size, uint64_t fmt,
			  uint64_t data, uint64_t data_len) noexcept
{
	const char *f = (const char *)fmt;
	uint64_t a[12] = {};
	char strings[512];
	size_t used = 0;
	if (data_len % 8 || data_len > sizeof(a) || (data_len && !data) ||
	    !f || (str_size && !str))
		return -EINVAL;
	if (data_len)
		memcpy(a, (const void *)data, data_len);
	uint64_t n = 0;
	for (const char *p = f; *p; p++) {
		unsigned char c = *p;
		if ((c < 0x20 && (c < '\t' || c > '\r')) || c == 0x7f)
			return -EINVAL;
		if (c != '%')
			continue;
		if (*++p == '%')
			continue;
		if (n >= data_len / 8)
			return -EINVAL;
		p += strspn(p, "0+- ");
		p += strspn(p, "0123456789");
		if (*p == 's') {
			if (used == sizeof(strings))
				return -ENOSPC;
			int64_t got = bpf_probe_read_str(
				(uint64_t)(strings + used),
				sizeof(strings) - used, a[n], 0, 0);
			if (got <= 0) {
				strings[used] = '\0';
				got = 1;
			}
			a[n++] = (uint64_t)(strings + used);
			used += (size_t)got;
			continue;
		}
		if (*p == 'c' || (*p == 'p' && !isalnum((unsigned char)p[1]))) {
			n++;
			continue;
		}
		p += (*p == 'l') + (*p == 'l' && p[1] == 'l');
		if (!*p || !strchr("diuxX", *p))
			return -EINVAL;
		n++;
	}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	int ret = snprintf((char *)str, str_size, f, a[0], a[1], a[2], a[3],
			   a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]);
#pragma GCC diagnostic pop
	return ret < 0 ? -EINVAL : (uint64_t)ret + 1;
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
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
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

// Tail-call targets always receive a 64-byte context buffer.
//
// The helper's ctx may be either host-owned memory from the region passed
// to bpftime_prog::bpftime_prog_exec (whose pointer and size are published
// per thread), or a replacement context the running BPF program built on
// its own BPF stack and passed as r1. The BPF ABI carries no size for the
// latter, so only pointers contained in the host entry region are bounded;
// replacement contexts keep the historical full 64-byte copy.
//
// Safety of a replacement context (the pointer actually lands on the
// program's BPF stack and 64 bytes are readable there) is a verifier/ABI
// precondition this helper cannot enforce without BPF-stack metadata; a
// malformed program pointing r1 outside its stack frame is tracked under
// the verifier-bypass work (issue #699).
static void bpftime_prepare_tail_call_context(char (&context)[64],
					      uint64_t ctx)
{
	constexpr size_t tail_call_context_size = 64;
	if (ctx == 0) {
		memset(context, 0, tail_call_context_size);
		return;
	}
	const uintptr_t ctx_addr = (uintptr_t)ctx;
	size_t copy_size = tail_call_context_size;
	if (bpftime::current_thread_exec_ctx.has_value()) {
		const auto &entry = *bpftime::current_thread_exec_ctx;
		const uintptr_t entry_begin =
			reinterpret_cast<uintptr_t>(entry.ptr);
		const uintptr_t entry_end = entry_begin + entry.size;
		if (ctx_addr >= entry_begin && ctx_addr < entry_end) {
			// Inside the host entry region (exact base or an
			// interior alias such as entry + 4): only the bytes
			// from the alias to the region end are known valid.
			copy_size = std::min(
				static_cast<size_t>(entry_end - ctx_addr),
				tail_call_context_size);
		}
		// Fully outside the region: a program-owned replacement
		// context; copy all 64 bytes as the ABI historically does.
	} else {
		// Helper reached without any published exec context: the
		// real size is unknown, so keep the historical 64-byte copy
		// (still capped to the destination buffer) and warn once.
		static std::atomic<bool> tail_call_ctx_info_warned{ false };
		if (!tail_call_ctx_info_warned.exchange(
			    true, std::memory_order_relaxed))
			SPDLOG_WARN(
				"tail_call: exec context info is unavailable; copying the full 64-byte tail-call context");
	}
	memcpy(context, reinterpret_cast<const void *>(ctx_addr),
	       copy_size);
	if (copy_size < tail_call_context_size) {
		memset(context + copy_size, 0,
		       tail_call_context_size - copy_size);
	}
}

static thread_local uint32_t current_tail_call_depth = 0;

scoped_async_tail_call_depth::scoped_async_tail_call_depth(
	uint32_t depth) noexcept
	: prev_depth(current_tail_call_depth)
{
	current_tail_call_depth = depth;
}

scoped_async_tail_call_depth::~scoped_async_tail_call_depth() noexcept
{
	current_tail_call_depth = prev_depth;
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
namespace
{
static std::atomic<uint32_t> async_tc_fork_gen{ 1 };
static const int async_tc_atfork = pthread_atfork(
	nullptr, nullptr, [] { async_tc_fork_gen.fetch_add(1); });

static bool async_tc_parse_hex(const char *&p, uintptr_t &out) noexcept
{
	uintptr_t v = 0;
	const char *s = p;
	for (; (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f'); ++p)
		v = (v << 4) | (*p <= '9' ? uintptr_t(*p - '0') : uintptr_t(*p - 'a' + 10));
	out = v;
	return p != s;
}

// Raw-syscall /proc/self/maps scan for sp's readable VMA (zero malloc/locks,
// cached per thread) so bounded stack snapshots never fault past stack top.
static bool async_tc_find_sp_vma(uintptr_t sp, uintptr_t &lo, uintptr_t &hi,
				 bool &is_main) noexcept
{
	int fd = (int)syscall(SYS_openat, AT_FDCWD, "/proc/self/maps",
			      O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	char buf[4096], line[160];
	size_t lp = 0;
	for (ssize_t n; (n = syscall(SYS_read, fd, buf, sizeof(buf))) > 0;) {
		for (ssize_t i = 0; i < n; ++i) {
			if (buf[i] != '\n') {
				if (lp + 1 < sizeof(line))
					line[lp++] = buf[i];
				continue;
			}
			line[lp] = '\0';
			const size_t len = lp;
			lp = 0;
			const char *p = line;
			uintptr_t s = 0, e = 0;
			if (async_tc_parse_hex(p, s) && *p++ == '-' &&
			    async_tc_parse_hex(p, e) && *p++ == ' ' &&
			    *p == 'r' && sp >= s && sp < e) {
				lo = s;
				hi = e;
				is_main = len >= 7 && memcmp(line + len - 7, "[stack]", 7) == 0;
				syscall(SYS_close, fd);
				return true;
			}
		}
	}
	syscall(SYS_close, fd);
	return false;
}

static bool try_offload_async_tail_call(const bpftime::bpftime_prog *prog,
					int idx, const void *next_ctx,
					size_t next_size) noexcept
{
	auto *ring = bpftime::shm_holder.global_shared_memory
			     .get_async_tail_call_ring();
	if (!ring || bpftime::current_perf_sample_override || !prog)
		return false;
	const uint8_t af = prog->get_async_flags(
		ring->prog_array_gen.load(std::memory_order_acquire));
	if (!(af & bpftime::ASYNC_FLAG_CHAIN_OK))
		return false;
	const uint16_t mask = ring->match_rule_mask(prog->prog_name(), idx);
	if (mask == 0)
		return false;
	bool trigger = false;
	for (uint32_t m = mask; m != 0; m &= (m - 1)) {
		const uint32_t r = static_cast<uint32_t>(__builtin_ctz(m));
		uint8_t &hits = bpftime_async_tail_call_hit_slot(r);
		if (hits < 255)
			++hits;
		if (hits >= ring->rules[r].nth)
			trigger = true;
	}
	if (!trigger || !bpftime::bpftime_try_offload_async_exec(
				prog, next_ctx, next_size,
				static_cast<uint8_t>(current_tail_call_depth),
				af))
		return false;
	bpftime::current_thread_tail_call_ret = 0;
	return true;
}
} // namespace
} // extern "C"

namespace bpftime
{
bool bpftime_try_offload_async_exec(const bpftime_prog *prog,
				    const void *next_ctx, size_t next_size,
				    uint8_t tail_call_depth,
				    uint8_t af) noexcept
{
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (!ring || current_perf_sample_override || !prog ||
	    prog->get_prog_fd() < 0 || !(af & ASYNC_FLAG_CHAIN_OK) ||
	    next_size > bpftime_async_tail_call_ring::MAX_CTX_BYTES)
		return false;

	struct thread_info {
		uint32_t gen;
		int pid, tid;
		uintptr_t lo, hi;
		bool vma_failed;
	};
	static __thread thread_info ti __attribute__((tls_model("initial-exec"))) = {};
	static __thread bool in_push __attribute__((tls_model("initial-exec"))) = false;
	if (in_push)
		return false;
	in_push = true;
	const uint32_t gen = async_tc_fork_gen.load(std::memory_order_relaxed);
	if (async_tc_atfork != 0 || ti.gen != gen) {
		ti = { gen, (int)syscall(SYS_getpid), (int)syscall(SYS_gettid),
		       0, 0, false };
	}

	const int slot_idx = bpftime_claim_or_get_async_slot();
	if (slot_idx < 0 ||
	    ring->slots[slot_idx].ready.load(std::memory_order_relaxed) != 0) {
		ring->sync_fallbacks.fetch_add(1, std::memory_order_relaxed);
		in_push = false;
		return false;
	}
	auto &slot = ring->slots[slot_idx];
	if (next_ctx && next_size > 0)
		memcpy(slot.ctx_buf, next_ctx, next_size);
	slot.ctx_len = static_cast<uint32_t>(next_size);
	slot.target_prog_fd = prog->get_prog_fd();
	slot.pid = ti.pid;
	slot.tid = ti.tid;
	slot.tail_call_depth = tail_call_depth;
	slot.ktime_ns = bpftime_ktime_get_ns(0, 0, 0, 0, 0);
	slot.comm[0] = '\0';
	(void)bpftime_get_current_comm(
		reinterpret_cast<uint64_t>(slot.comm), sizeof(slot.comm), 0, 0, 0);
	uint64_t cookie = 0;
	slot.has_cookie = bpftime_get_current_thread_cookie(&cookie) ? 1 : 0;
	slot.attach_cookie = slot.has_cookie ? cookie : 0;
	slot.func_ip = attach::current_thread_attach_func_ip;

	uint64_t fsbase = 0, sp = 0;
#if defined(__x86_64__)
	__asm__ volatile("mov %%fs:0, %0" : "=r"(fsbase));
	constexpr size_t sp_off = 19 * 8;
#else
	__asm__ volatile("mrs %0, tpidr_el0" : "=r"(fsbase));
	constexpr size_t sp_off = 31 * 8;
#endif
	slot.fsbase = fsbase;
	uint32_t stack_len = 0;
	if ((af & ASYNC_FLAG_STACK_SNAP) && ring->max_stack_bytes > 0 &&
	    next_size >= sp_off + 8) {
		memcpy(&sp, slot.ctx_buf + sp_off, 8);
		if (sp != 0) {
			uintptr_t copy_hi = (sp >= ti.lo && sp < ti.hi) ? ti.hi : 0;
			if (!copy_hi && !ti.vma_failed) {
				uintptr_t vlo = 0, vhi = 0;
				bool is_main = false;
				if (async_tc_find_sp_vma(sp, vlo, vhi, is_main) &&
				    ((fsbase > sp && fsbase <= vhi &&
				      (fsbase - sp) <= (64ULL << 20)) ||
				     is_main)) {
					ti.lo = vlo;
					ti.hi = (fsbase > sp && fsbase <= vhi &&
						 (fsbase - sp) <= (64ULL << 20)) ?
							static_cast<uintptr_t>(fsbase) : vhi;
					copy_hi = ti.hi;
				} else {
					ti.vma_failed = true;
				}
			}
			if (copy_hi > sp) {
				stack_len = static_cast<uint32_t>(std::min<size_t>(
					copy_hi - sp, ring->max_stack_bytes));
				memcpy(ring->stack_buf(static_cast<uint32_t>(slot_idx)),
				       reinterpret_cast<const void *>(sp), stack_len);
			}
		}
	}
	slot.stack_rsp = sp;
	slot.stack_len = stack_len;
	slot.executing = 0;
	slot.ready.store(1, std::memory_order_release);
	ring->enqueued.fetch_add(1, std::memory_order_relaxed);
	in_push = false;
	return true;
}
} // namespace bpftime
#else
} // extern "C"
namespace bpftime
{
bool bpftime_try_offload_async_exec(const bpftime_prog *, const void *, size_t,
				    uint8_t, uint8_t) noexcept
{
	return false;
}
} // namespace bpftime
#endif
extern "C" {

uint64_t bpftime_tail_call(uint64_t ctx, uint64_t prog_array,
			   uint64_t index) noexcept
{
	int fd = (int)prog_array;
	if (!bpftime_is_prog_array(fd)) {
		SPDLOG_ERROR("Expected fd {} to be a prog array fd", fd);
		return -1;
	}
	int idx = index;

	int *to_call_id_ptr = (int *)bpftime_map_lookup_elem(fd, &idx);
	if (!to_call_id_ptr) {
		SPDLOG_ERROR("Unable to lookup index {} of prog array {}", idx,
			     fd);
		return -1;
	}
	int to_call_fd = *to_call_id_ptr;
	SPDLOG_DEBUG("tail call helper: calling prog fd {}", to_call_fd);

	if (bpftime_is_prog_fd(to_call_fd)) {
		// Keep the kernel-compatible 32-call cap on foreground workload
		// threads, and allow 128 tail calls on out-of-process collector
		// threads (software perf sampling / async tail-call drain).
		const uint32_t max_tail_call_cnt =
			bpftime::current_perf_sample_override ? 128u : 32u;
		if (current_tail_call_depth >= max_tail_call_cnt) {
			SPDLOG_ERROR("tail call depth limit exceeded");
			return -1;
		}
		struct tail_call_depth_guard {
			uint32_t &depth;
			explicit tail_call_depth_guard(uint32_t &depth)
				: depth(depth)
			{
				depth++;
			}
			~tail_call_depth_guard()
			{
				depth--;
			}
		} guard(current_tail_call_depth);

		auto compile_tail_call_target =
			[&]() -> std::unique_ptr<bpftime::bpftime_prog> {
			const auto *handler =
				std::get_if<bpftime::bpf_prog_handler>(
					&bpftime::shm_holder.global_shared_memory
						.get_handler(to_call_fd));
			if (handler == nullptr)
				return nullptr;
			auto target = std::make_unique<bpftime::bpftime_prog>(
				handler->insns.data(), handler->insns.size(),
				handler->name.c_str());
			target->set_prog_fd(to_call_fd);
			if (bpftime::load_prog_and_helpers(
				    target.get(),
				    bpftime::bpftime_get_runtime_config()) < 0)
				return nullptr;
			return target;
		};

		bpftime::bpftime_prog *prog = nullptr;
		std::unique_ptr<bpftime::bpftime_prog> fallback;
		if (auto *cache = bpftime::current_test_run_prog_cache;
		    __builtin_expect(cache != nullptr, 0)) {
			if (auto it = cache->find(to_call_fd);
			    it != cache->end()) {
				prog = it->second.get();
			} else {
				auto target = compile_tail_call_target();
				if (!target)
					return -1;
				prog = target.get();
				cache->emplace(to_call_fd, std::move(target));
			}
		} else {
			if (auto *attach_ctx = ::try_get_global_attach_ctx();
			    attach_ctx != nullptr)
				prog = attach_ctx->find_instantiated_prog(
					to_call_fd);
			if (prog == nullptr) {
				fallback = compile_tail_call_target();
				if (!fallback)
					return -1;
				prog = fallback.get();
			}
		}

		char context[64];
		void *next_context = context;
		size_t next_size = sizeof(context);
		// Preserve complete register contexts and their writes across
		// userspace tail calls. The exec metadata bounds interior aliases;
		// short and program-built contexts keep the existing padded copy.
		if (const auto &entry = bpftime::current_thread_exec_ctx; entry) {
			const auto begin = reinterpret_cast<uintptr_t>(entry->ptr);
			if (ctx >= begin && ctx - begin < entry->size) {
				const size_t remaining = entry->size - (ctx - begin);
				if (remaining > sizeof(context)) {
					next_context = reinterpret_cast<void *>(ctx);
					next_size = remaining;
				}
			}
		}
		if (next_context == context)
			bpftime_prepare_tail_call_context(context, ctx);
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
		if (try_offload_async_tail_call(prog, idx, next_context,
						next_size))
			return 0;
#endif
		uint64_t retval = 0;
		int err = prog->bpftime_prog_exec(next_context, next_size, &retval);
		if (err < 0) {
			SPDLOG_ERROR(
				"Failed to execute userspace tail call target fd {}",
				to_call_fd);
			return -1;
		}
		bpftime::current_thread_tail_call_ret = retval;
		return 0;
	}

#if __linux__ && defined(BPFTIME_BUILD_WITH_LIBBPF)
	char context[64];
	bpftime_prepare_tail_call_context(context, ctx);
	LIBBPF_OPTS(bpf_test_run_opts, run_opts, .ctx_in = context,
		    // .ctx_out = context_out,
		    .ctx_size_in = sizeof(context),
		    // .ctx_size_out = sizeof(context_out)
	);
	int err = bpf_prog_test_run_opts(to_call_fd, &run_opts);
	if (err < 0) {
		close(to_call_fd);
		SPDLOG_ERROR("Failed to run kernel program: {}", errno);
		return -1;
	}
	close(to_call_fd);
	bpftime::current_thread_tail_call_ret = run_opts.retval;
	return 0;
#else
	SPDLOG_ERROR(
		"tail_call to kernel program fd {} requires libbpf support",
		to_call_fd);
	return -ENOTSUP;
#endif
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

// From https://github.com/microsoft/ebpf-for-windows
int64_t bpftime_csum_diff(const void *from, int from_size, const void *to,
			  int to_size, int seed) noexcept
{
	int csum_diff = -EINVAL;

	if ((from_size % 4 != 0) || (to_size % 4 != 0)) {
		// size of buffers should be a multiple of 4.
		goto Exit;
	}

	csum_diff = seed;
	if (to != NULL) {
		for (int i = 0; i < to_size / 2; i++) {
			csum_diff += (uint16_t)(*((uint16_t *)to + i));
		}
	}
	if (from != NULL) {
		for (int i = 0; i < from_size / 2; i++) {
			csum_diff += (uint16_t)(~*((uint16_t *)from + i));
		}
	}

	// Adding 16-bit unsigned integers or their one's complement will
	// produce a positive 32-bit integer, unless the length of the buffers
	// is so long, that the signed 32 bit output overflows and produces a
	// negative result.
	if (csum_diff < 0) {
		csum_diff = -EINVAL;
	}
Exit:
	return csum_diff;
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

using namespace bpftime;

int64_t bpftime_get_stackid(uint64_t ctx_raw, uint64_t map_raw, uint64_t flags,
			    uint64_t, uint64_t) noexcept
{
	(void)ctx_raw;
	if (!(flags & BPF_F_USER_STACK)) {
		SPDLOG_ERROR(
			"bpftime_get_stackid only supports collect user stack!");
		return -ENOTSUP;
	}

	const int ATTACH_UPROBE = 6;

	auto *attach_ctx = ::try_get_global_attach_ctx();
	if (attach_ctx == nullptr)
		return -ENOTSUP;
	auto attach_impl =
		attach_ctx->get_attach_impl_by_attach_type(ATTACH_UPROBE);
	if (!attach_impl.has_value()) {
		SPDLOG_ERROR(
			"Unable to get stack id: frida_uprobe_attach_impl not registered");
		return -ENOTSUP;
	}
	attach::stack_walk_data walk;
	(void)(*attach_impl)
		->call_attach_specific_function("generate_stack", &walk);
	// No frames is normal when the probe has no unwinding context, such as a
	// syscall-trace or tracepoint program whose pt_regs was synthesized:
	// treat it as an empty stack without allocating on the host heap (which
	// can deadlock if the syscall fired while libc malloc held its arena lock).
	const uint64_t *frames = walk.frames;
	size_t frame_count = walk.count;

	auto frames_to_skip = static_cast<size_t>(flags & BPF_F_SKIP_FIELD_MASK);
	SPDLOG_DEBUG("Skipping {} frames", frames_to_skip);
	if (frames_to_skip >= frame_count) {
		frame_count = 0;
	} else {
		frames += frames_to_skip;
		frame_count -= frames_to_skip;
	}
	SPDLOG_DEBUG("After skipping, collected {} frames", frame_count);
	int real_map_fd = (int)map_raw;
	if (!shm_holder.global_shared_memory.is_stack_trace_map_fd(real_map_fd))
		return -EINVAL;
	auto impl = shm_holder.global_shared_memory.try_get_stack_trace_impl(
		real_map_fd);
	if (!impl.has_value() || *impl == nullptr)
		return -EINVAL;
	int ret = (*impl)->fill_stack_trace(frames, frame_count,
					    flags & BPF_F_REUSE_STACKID,
					    flags & BPF_F_FAST_STACK_CMP);

	SPDLOG_DEBUG("Got stackid {}", ret);
	// Keep negative errno values (e.g. -EEXIST on a collision) intact;
	// valid stack ids are non-negative and unchanged by the conversion.
	return ret;
}

int64_t bpftime_get_stack(uint64_t ctx_raw, uint64_t buf, uint64_t size,
			  uint64_t flags, uint64_t) noexcept
{
	if (!(flags & BPF_F_USER_STACK)) {
		SPDLOG_DEBUG(
			"bpftime_get_stack only supports collect user stack!");
		return -ENOTSUP;
	}
	if (flags & BPF_F_USER_BUILD_ID) {
		SPDLOG_ERROR("bpftime_get_stack doesn't support buildid!");
		return -ENOTSUP;
	}
	auto *buffer = reinterpret_cast<void *>(static_cast<uintptr_t>(buf));
	if (size % sizeof(uint64_t) != 0) {
		SPDLOG_ERROR(
			"bpftime_get_stack buffer size must be a multiple of {} bytes",
			sizeof(uint64_t));
		if (size > 0)
			memset(buffer, 0, size);
		return -EINVAL;
	}
	const int ATTACH_UPROBE = 6;

	auto *attach_ctx = ::try_get_global_attach_ctx();
	if (attach_ctx == nullptr)
		return -ENOTSUP;
	auto attach_impl =
		attach_ctx->get_attach_impl_by_attach_type(ATTACH_UPROBE);
	if (!attach_impl.has_value()) {
		SPDLOG_ERROR(
			"Unable to get stack id: frida_uprobe_attach_impl not registered");
		return -ENOTSUP;
	}
	attach::stack_walk_data walk;
	auto raw_ptr = (*attach_impl)
			       ->call_attach_specific_function("generate_stack",
							       &walk);
	if (raw_ptr == nullptr || walk.count == 0) {
		// No frames: the probe ran where no userspace stack can be
		// unwound, such as a syscall-trace or tracepoint program
		// whose pt_regs was synthesized. The kernel reports that as
		// an empty stack, so copy nothing and report zero bytes
		// instead of an error the program would have to special-case.
		SPDLOG_DEBUG("No stack frames available");
		if (size > 0)
			memset(buffer, 0, size);
		return 0;
	}
	const uint64_t *frames = walk.frames;
	size_t frame_count = walk.count;

	auto frames_to_skip = static_cast<size_t>(flags & BPF_F_SKIP_FIELD_MASK);
	SPDLOG_DEBUG("Skipping {} frames", frames_to_skip);
	if (frames_to_skip > frame_count) {
		if (size > 0)
			memset(buffer, 0, size);
		return -EFAULT;
	}

	// Both operands must be the same type: on arm64 Darwin uint64_t is
	// unsigned long long while size_t is unsigned long, which libc++ rejects.
	auto frames_to_copy =
		std::min(static_cast<size_t>(frame_count - frames_to_skip),
			 static_cast<size_t>(size / sizeof(uint64_t)));
	auto size_to_copy = frames_to_copy * sizeof(uint64_t);
	SPDLOG_DEBUG("Copied {} bytes of stack", size_to_copy);
	if (size_to_copy > 0)
		memcpy(buffer, frames + frames_to_skip, size_to_copy);
	if (size > size_to_copy)
		memset(static_cast<char *>(buffer) + size_to_copy, 0,
		       size - size_to_copy);
	return static_cast<int64_t>(size_to_copy);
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

int bpftime_helper_group::register_helper(const bpftime_helper_info &info)
{
	if (static_entries != nullptr)
		return -EROFS;
	for (size_t i = 0; i < entry_count; ++i)
		if (inline_entries[i].index == info.index)
			return -EEXIST;
	if (entry_count >= MAX_DYNAMIC_HELPERS)
		return -ENOSPC;
	inline_entries[entry_count++] = info;
	return 0;
}

int bpftime_helper_group::add_helper_group_to_prog(bpftime_prog *prog) const
{
	const bpftime_helper_info *items = entries();
	for (size_t i = 0; i < entry_count; ++i)
		prog->bpftime_prog_register_raw_helper(items[i]);
	return 0;
}

std::vector<int32_t> bpftime_helper_group::get_helper_ids() const
{
	std::vector<int32_t> result;
	result.reserve(entry_count);
	const bpftime_helper_info *items = entries();
	for (size_t i = 0; i < entry_count; ++i)
		result.push_back(static_cast<int32_t>(items[i].index));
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
		{ BPF_FUNC_get_current_task_btf, "bpf_get_current_task_btf", bpftime_get_current_task_btf },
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
