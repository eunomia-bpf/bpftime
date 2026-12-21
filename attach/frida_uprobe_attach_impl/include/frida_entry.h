// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_pt_regs.h>
#include <stddef.h>

enum { FRIDA_ENTER, FRIDA_LEAVE, FRIDA_OVERRIDE, FRIDA_REPLACE };
struct frida_entry;
struct frida_link {
	frida_link *next, *by_id;
	frida_entry *owner;
	int id;
	unsigned kind;
	void (*invoke)(frida_link *, bpftime_pt_regs *);
	void (*destroy)(frida_link *);
};

struct frida_manager {
	struct _GumInterceptor *gum;
	struct _GumBacktracer *tracer;
	// Chained buckets impose no limit on link count.
	frida_entry *targets[127];
	frida_link *links[127];
};

#pragma GCC visibility push(hidden)
extern "C" {
using frida_helper = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
				  uint64_t) noexcept;
void frida_helpers(void *,
		   void (*)(void *, unsigned, const char *, frida_helper));
void frida_init(frida_manager *, bool fuzzy);
void frida_destroy(frida_manager *);
void *frida_stack(struct _GumBacktracer *, const char *, size_t, void *,
		  size_t);
int frida_prepare(frida_manager *, void *, int, bool, frida_link *);
int frida_bind(frida_manager *, frida_link *, int id);
int frida_detach_id(frida_manager *, int id);
int frida_detach_address(frida_manager *, const void *addr);
}
#pragma GCC visibility pop
