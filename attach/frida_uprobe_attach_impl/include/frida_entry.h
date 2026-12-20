// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_pt_regs.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { FRIDA_ENTER, FRIDA_LEAVE, FRIDA_OVERRIDE };
typedef struct frida_entry frida_entry;
typedef struct frida_callback frida_callback;
struct frida_callback {
	frida_callback *next, *by_id;
	frida_entry *owner;
	int id;
	unsigned kind;
	void (*invoke)(frida_callback *, bpftime_pt_regs *);
	void (*destroy)(frida_callback *);
};

typedef struct frida_manager {
	struct _GumInterceptor *gum;
	struct _GumBacktracer *tracer;
	// Collisions chain through nodes, so the bucket count never caps links.
	frida_entry *targets[127];
	frida_callback *links[127];
} frida_manager;

const char *frida_error_name(int err);
void frida_init(frida_manager *, bool fuzzy);
void frida_destroy(frida_manager *);
size_t frida_backtrace(struct _GumBacktracer *, uint64_t *frames, size_t limit);
int frida_prepare(frida_manager *, void *addr, frida_callback *);
int frida_bind(frida_manager *, frida_callback *, int id);
int frida_detach_id(frida_manager *, int id);
int frida_detach_address(frida_manager *, const void *addr);

#ifdef __cplusplus
}
#endif
