// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_pt_regs.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
typedef struct _GumBacktracer GumBacktracer;
typedef struct _GumInvocationListener GumInvocationListener;
typedef struct _GumInterceptor GumInterceptor;
#else
#include <frida-gum.h>
#endif

struct frida_callback {
	struct frida_callback *next;
	int id;
	void *data;
	void (*invoke)(void *, bpftime_pt_regs *);
};

// One function shares its entry and return listeners, or has one replacement.
struct frida_entry {
	GumInterceptor *interceptor;
	void *function;
	GumInvocationListener *listeners[2];
	struct frida_callback *enter, *leave, *override_cb;
	bool replaced;
};

size_t frida_backtrace(GumBacktracer *tracer, uint64_t *frames, size_t limit);
int frida_listen(struct frida_entry *entry, bool leave);
int frida_replace(struct frida_entry *entry);
void frida_skip_callback(struct frida_callback *cb);
void frida_detach(struct frida_entry *entry);

#ifdef __cplusplus
}
#endif
