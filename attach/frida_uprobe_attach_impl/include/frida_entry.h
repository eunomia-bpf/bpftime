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
typedef struct frida_link frida_link;
struct frida_link {
	frida_link *next, *by_id;
	frida_entry *owner;
	int id;
	unsigned kind;
	void (*invoke)(frida_link *, bpftime_pt_regs *);
	void (*destroy)(frida_link *);
};

typedef struct frida_manager {
	struct _GumInterceptor *gum;
	struct _GumBacktracer *tracer;
	// Chained buckets impose no limit on link count.
	frida_entry *targets[127];
	frida_link *links[127];
} frida_manager;

const char *frida_error_name(int err);
void frida_init(frida_manager *, bool fuzzy);
void frida_destroy(frida_manager *);
size_t frida_backtrace(struct _GumBacktracer *, uint64_t *frames, size_t limit);
int frida_prepare(frida_manager *, void *addr, frida_link *);
int frida_bind(frida_manager *, frida_link *, int id);
int frida_detach_id(frida_manager *, int id);
int frida_detach_address(frida_manager *, const void *addr);

#ifdef __cplusplus
}
#endif
