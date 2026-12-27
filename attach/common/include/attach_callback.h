// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The runtime owns this view for the lifetime of the calling thread.
struct bpftime_callbacks {
	uintptr_t ip;
	unsigned depth;
	bool suppressed;
	uint64_t generation;
	unsigned signal_depth;
};
struct bpftime_callbacks *bpftime_callback_state(void);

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
