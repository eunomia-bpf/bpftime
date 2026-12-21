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
	frida_entry *targets[127];
	frida_link *links[127];
};

#pragma GCC visibility push(hidden)
extern "C" {
int frida_helpers(void *, bpftime_helper_register_fn, void *);
void frida_init(frida_manager *, bool fuzzy);
void frida_destroy(frida_manager *);
int frida_stack(frida_manager *, uint64_t *, size_t);
int frida_attach(frida_manager *, void *, int, bool, int, bpftime_attach_run_fn,
                 void *, void (*)(void *));
int frida_detach_id(frida_manager *, int id);
int frida_detach_address(frida_manager *, const void *addr);
}
#pragma GCC visibility pop
