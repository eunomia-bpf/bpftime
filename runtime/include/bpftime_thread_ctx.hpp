/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_THREAD_CTX_HPP
#define BPFTIME_THREAD_CTX_HPP
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace bpftime
{
// ABI-stable userspace task_struct. Its compile-time offsets are shared with
// the synthetic BTF emitter, which is served only when the host kernel exposes
// no readable /sys/kernel/btf/vmlinux. The static_asserts below lock the ABI.
struct alignas(8) bpftime_task_struct {
	int32_t pid, tgid;
	uint32_t state, flags;
	uint64_t nvcsw, nivcsw, sum_exec_runtime, tpbase;
	char comm[16];
	uint8_t reserved[64];
};
static_assert(sizeof(bpftime_task_struct) == 128 &&
	      std::is_standard_layout_v<bpftime_task_struct> &&
	      offsetof(bpftime_task_struct, pid) == 0 &&
	      offsetof(bpftime_task_struct, tpbase) == 40 &&
	      offsetof(bpftime_task_struct, comm) == 48);

// Size of the per-thread task region inside one fixed slot. When the host
// /sys/kernel/btf/vmlinux is readable the runtime writes pid/tgid and the
// thread pointer at the real kernel task_struct offsets, so the region must
// reach the deepest of them (thread.fsbase / thread.uw.tp_value). Kernel
// task_struct layouts vary in size; 64 KiB is the same upper bound the
// previous per-thread heap allocation used, so every host offset it could
// write still fits. It costs nothing until a page is touched: the whole pool
// is demand-paged .bss, and each bound thread only residents the pages up to
// its deepest written offset (a few pages on ordinary kernels).
constexpr size_t kTaskStorageSize = 65536;

// One fixed slot per thread from a pre-zeroed .bss pool: a 128 B hot-state
// header, then the task region at offset 128 (no freelist-link overlap).
struct alignas(64) bpftime_thread_ctx {
	enum : uint8_t {
		FLAG_HAS_COOKIE = 1u << 0,
		FLAG_HAS_TAIL_RET = 1u << 1,
		FLAG_VCPU_LEASED = 1u << 2,
		FLAG_PREFER_ASYNC = 1u << 3,
		FLAG_ASYNC_TC_DIRTY = 1u << 4,
		FLAG_HAS_EXEC_CTX = 1u << 5,
	};
	uint32_t next_free; // lock-free freelist link, relaxed atomics
	uint8_t flags;
	uint8_t header_pad0[3];
	uint64_t bpf_cookie, tail_call_ret, prng_state, cached_host_identity;
	int64_t cached_tid; // 0 = unresolved on both platforms
	uint32_t tail_call_depth;
	// Zero is unset; platform_utils stores these as value + 1.
	int32_t bpf_cpu, real_cpu, async_slot;
	uint32_t async_hint;
	uint8_t async_tc_hits[16];
	uint8_t header_pad[44]; // header ends at 128 bytes
	// Host BTF readable: pid/tgid and the thread pointer are written at
	// the resolved host task_struct offsets, matching the host BTF served
	// to CO-RE programs. Host BTF absent: bpftime_task_struct is overlaid
	// at offset 0 and matches the served synthetic BTF byte-for-byte.
	union {
		bpftime_task_struct synthetic;
		uint8_t task_bytes[kTaskStorageSize];
	} task;
	// Cold per-thread state, kept out of the hot 128 B header.
	const void *exec_ctx_ptr;
	size_t exec_ctx_size;
	const void *perf_override;
	uintptr_t async_ti_lo, async_ti_hi;
	uint32_t async_ti_gen;
	int32_t async_ti_pid, async_ti_tid;
	uint8_t async_ti_vma_failed, async_ti_in_push;
};
static_assert(offsetof(bpftime_thread_ctx, next_free) == 0 &&
	      offsetof(bpftime_thread_ctx, task) == 128 &&
	      std::is_trivially_destructible_v<bpftime_thread_ctx> &&
	      std::is_trivially_copyable_v<bpftime_thread_ctx> &&
	      std::is_standard_layout_v<bpftime_thread_ctx>);
#if defined(__linux__)
#define BPFTIME_IE_TLS __attribute__((tls_model("initial-exec")))
#else
#define BPFTIME_IE_TLS
#endif
// The guard stays outside the pool so fail-open binding keeps hook -> libc ->
// hook reentrancy protection.
extern thread_local bpftime_thread_ctx *g_thread_ctx BPFTIME_IE_TLS;
extern thread_local uint32_t g_thread_ctx_reentry BPFTIME_IE_TLS;
#undef BPFTIME_IE_TLS
// Hot path: one initial-exec TLS load and two compares; nullptr while unbound,
// during teardown (sentinel 1) and after fail open.
inline bpftime_thread_ctx *current_thread_ctx_if_present() noexcept
{
	auto *ctx = g_thread_ctx;
	if (ctx == nullptr || ctx == reinterpret_cast<bpftime_thread_ctx *>(
					     static_cast<uintptr_t>(1)))
		return nullptr;
	return ctx;
}
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
// One resolved current-task layout decision, shared by every consumer. The
// syscall server reads use_host_btf to decide whether to pass through the
// host /sys/kernel/btf/vmlinux or serve the synthetic BTF, and the runtime
// writes pid/tgid and the thread pointer at these same offsets. Both call
// this exact function, so the layout advertised through the served BTF can
// never diverge from the bytes bpftime_get_current_task() writes.
struct current_task_btf_layout {
	bool use_host_btf;
	uint32_t pid_off;
	uint32_t tgid_off;
	uint32_t tpbase_off;
};
// The optional host BTF path keeps the default /sys/kernel/btf/vmlinux
// behavior for every production caller while letting tests force the
// missing-host fallback without user namespaces or capability changes.
const current_task_btf_layout &
bpftime_resolve_current_task_btf_layout(
	const char *host_btf_path = "/sys/kernel/btf/vmlinux") noexcept;
#endif
// Cold path: lazily bind a pool slot; fail open on exhaustion or key failure.
bpftime_thread_ctx *get_thread_ctx() noexcept;
uint64_t thread_ctx_overflow_count() noexcept;
uint32_t thread_ctx_reentry_enter() noexcept;
void thread_ctx_reentry_leave() noexcept;

struct exec_ctx_saved {
	const void *ptr;
	size_t size;
	bool has;
};

inline bool thread_bpf_cookie(uint64_t &out) noexcept
{
	auto *ctx = current_thread_ctx_if_present();
	if (ctx == nullptr ||
	    !(ctx->flags & bpftime_thread_ctx::FLAG_HAS_COOKIE))
		return false;
	out = ctx->bpf_cookie;
	return true;
}

inline void set_thread_bpf_cookie(uint64_t cookie) noexcept
{
	if (auto *ctx = get_thread_ctx()) {
		ctx->bpf_cookie = cookie;
		ctx->flags |= bpftime_thread_ctx::FLAG_HAS_COOKIE;
	}
}

inline void clear_thread_bpf_cookie() noexcept
{
	if (auto *ctx = current_thread_ctx_if_present())
		ctx->flags &= ~bpftime_thread_ctx::FLAG_HAS_COOKIE;
}

inline void set_thread_tail_call_ret(uint64_t value) noexcept
{
	if (auto *ctx = get_thread_ctx()) {
		ctx->tail_call_ret = value;
		ctx->flags |= bpftime_thread_ctx::FLAG_HAS_TAIL_RET;
	}
}

// Returns the stored result or `fallback`, then clears it (optional::reset).
inline uint64_t take_thread_tail_call_ret(uint64_t fallback) noexcept
{
	auto *ctx = current_thread_ctx_if_present();
	if (ctx == nullptr ||
	    !(ctx->flags & bpftime_thread_ctx::FLAG_HAS_TAIL_RET))
		return fallback;
	const uint64_t value = ctx->tail_call_ret;
	ctx->flags &= ~bpftime_thread_ctx::FLAG_HAS_TAIL_RET;
	return value;
}

inline exec_ctx_saved save_thread_exec_ctx() noexcept
{
	auto *ctx = current_thread_ctx_if_present();
	if (ctx == nullptr ||
	    !(ctx->flags & bpftime_thread_ctx::FLAG_HAS_EXEC_CTX))
		return { nullptr, 0, false };
	return { ctx->exec_ctx_ptr, ctx->exec_ctx_size, true };
}

inline void set_thread_exec_ctx(const void *ptr, size_t size) noexcept
{
	if (auto *ctx = get_thread_ctx()) {
		ctx->exec_ctx_ptr = ptr;
		ctx->exec_ctx_size = size;
		ctx->flags |= bpftime_thread_ctx::FLAG_HAS_EXEC_CTX;
	}
}

inline void restore_thread_exec_ctx(exec_ctx_saved saved) noexcept
{
	if (auto *ctx = current_thread_ctx_if_present()) {
		ctx->exec_ctx_ptr = saved.ptr;
		ctx->exec_ctx_size = saved.size;
		ctx->flags =
			(ctx->flags & ~bpftime_thread_ctx::FLAG_HAS_EXEC_CTX) |
			(saved.has ? bpftime_thread_ctx::FLAG_HAS_EXEC_CTX : 0);
	}
}

} // namespace bpftime

#endif // BPFTIME_THREAD_CTX_HPP
