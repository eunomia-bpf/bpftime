// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stdint.h>
struct frida_link;

#ifdef __cplusplus
extern "C" {
#endif

struct override_return_set_callback {
	void (*fn)(void *, uint64_t, uint64_t);
	void *ctx;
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

#ifdef __cplusplus
}
#else
#include <stdatomic.h>
extern atomic_bool process_attach_callbacks_suppressed;

static inline bool bpftime_enter_callback(void)
{
	if (atomic_load_explicit(&process_attach_callbacks_suppressed,
				 memory_order_acquire))
		return false;
	struct bpftime_callbacks *state = bpftime_callback_state();
	if (!state || state->suppressed || state->depth)
		return false;
	++state->depth;
	++state->generation;
	return true;
}
#endif
