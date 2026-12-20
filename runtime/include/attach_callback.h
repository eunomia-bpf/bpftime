// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Per-variable initial-exec keeps Linux callbacks off __tls_get_addr (which
// can re-enter malloc) without imposing the TLS model on nvcc or plugins.
#if defined(__linux__) && !defined(__CUDACC__)
#define BPFTIME_ATTACH_TLS_IE __attribute__((tls_model("initial-exec")))
#else
#define BPFTIME_ATTACH_TLS_IE
#endif

#ifdef __cplusplus
#include <atomic>
namespace bpftime::attach
{
extern "C" {
// Emit the inline definitions even when only C callbacks reference them.
#define BPFTIME_CALLBACK_TLS                                                   \
	BPFTIME_ATTACH_TLS_IE inline constinit thread_local                    \
		__attribute__((used))
inline std::atomic<bool> process_attach_callbacks_suppressed
	__attribute__((used)){ false };
#else
#include <stdatomic.h>
#define BPFTIME_CALLBACK_TLS BPFTIME_ATTACH_TLS_IE extern __thread
extern atomic_bool process_attach_callbacks_suppressed;
#endif

// Keep the return callback trivial: a TLS destructor registers through
// __cxa_thread_atexit, which allocates on first thread touch.
struct override_return_set_callback {
#ifdef __cplusplus
	void (*fn)(void *, uint64_t, uint64_t) noexcept = nullptr;
	void *ctx = nullptr;

	constexpr bool has_value() const noexcept
	{
		return fn != nullptr;
	}
	constexpr explicit operator bool() const noexcept
	{
		return has_value();
	}
	constexpr void reset() noexcept
	{
		*this = {};
	}
	void operator()(uint64_t ctx_val, uint64_t value) const noexcept
	{
		fn(ctx, ctx_val, value);
	}
#else
	void (*fn)(void *, uint64_t, uint64_t);
	void *ctx;
#endif
};

BPFTIME_CALLBACK_TLS struct override_return_set_callback
	curr_thread_override_return_callback;
BPFTIME_CALLBACK_TLS uintptr_t current_thread_attach_func_ip;
BPFTIME_CALLBACK_TLS unsigned current_thread_attach_callback_depth;
BPFTIME_CALLBACK_TLS bool current_thread_attach_callbacks_suppressed;
BPFTIME_CALLBACK_TLS unsigned long long current_thread_attach_event_generation;
#undef BPFTIME_CALLBACK_TLS

static inline bool bpftime_enter_callback(void)
{
#ifdef __cplusplus
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
#else
	if (atomic_load_explicit(&process_attach_callbacks_suppressed,
				 memory_order_acquire))
#endif
		return false;
	if (current_thread_attach_callbacks_suppressed ||
	    current_thread_attach_callback_depth)
		return false;
	++current_thread_attach_callback_depth;
	// Advance event-scoped helper caches once per outer callback.
	++current_thread_attach_event_generation;
	return true;
}

#ifdef __cplusplus
}
} // namespace bpftime::attach
#endif
