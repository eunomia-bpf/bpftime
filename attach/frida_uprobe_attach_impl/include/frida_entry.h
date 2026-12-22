// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_pt_regs.h>
#include <stddef.h>

#include <bpftime_attach_ops.h>
struct frida_entry;
struct frida_link;
struct frida_manager {
	struct _GumInterceptor *gum;
	struct _GumBacktracer *tracer;
	// Chained buckets impose no limit on link count.
	struct frida_entry *targets[127];
	struct frida_link *links[127];
};

#ifdef __cplusplus
extern "C" {
#endif
// Register once, before initialization, with an exclusive attach context.
int bpftime_frida_uprobe_register(bpftime_attach_ctx *ctx);

#pragma GCC visibility push(hidden)
int frida_helpers(void *, bpftime_helper_register_fn, void *);
void frida_init(struct frida_manager *, bool fuzzy);
void frida_destroy(struct frida_manager *);
int frida_stack(struct frida_manager *, uint64_t *, size_t);
int frida_attach(struct frida_manager *, void *, int, bool, int, bpftime_attach_run_fn,
                 void *, void (*)(void *));
int frida_detach_id(struct frida_manager *, int id);
int frida_detach_address(struct frida_manager *, const void *addr);
#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif
