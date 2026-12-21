// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stdint.h>
struct frida_link;

#ifdef __cplusplus
#include <atomic>
namespace bpftime::attach
{
extern "C" {
inline std::atomic<bool> process_attach_callbacks_suppressed
	__attribute__((used)){ false };
#else
#include <stdatomic.h>
extern atomic_bool process_attach_callbacks_suppressed;
#endif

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

// The runtime owns this view for the lifetime of the calling thread.
struct bpftime_callbacks {
	struct override_return_set_callback override_cb;
	uintptr_t ip;
	unsigned depth;
	bool suppressed;
	uint64_t generation;
	struct signal_callback_context *signal;
	unsigned signal_depth;
	void *cpu_context;
	struct frida_link *next_callback;
};
struct bpftime_callbacks *bpftime_callback_state(void);

#define curr_thread_override_return_callback bpftime_callback_state()->override_cb
#define current_thread_attach_func_ip bpftime_callback_state()->ip
#define current_thread_attach_event_generation bpftime_callback_state()->generation
#define current_thread_attach_callback_depth bpftime_callback_state()->depth
#define current_thread_attach_callbacks_suppressed bpftime_callback_state()->suppressed
#define current_signal_callback bpftime_callback_state()->signal
#define signal_handler_depth bpftime_callback_state()->signal_depth

static inline bool bpftime_enter_callback(void)
{
#ifdef __cplusplus
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
#else
	if (atomic_load_explicit(&process_attach_callbacks_suppressed,
				 memory_order_acquire))
#endif
		return false;
	struct bpftime_callbacks *state = bpftime_callback_state();
	if (state->suppressed || state->depth)
		return false;
	++state->depth;
	++state->generation;
	return true;
}

#ifdef __cplusplus
}
} // namespace bpftime::attach
#endif
