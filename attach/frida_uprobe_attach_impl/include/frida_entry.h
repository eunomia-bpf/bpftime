// SPDX-License-Identifier: MIT
#pragma once
#include <frida-gum.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// One function shares its entry and return listeners, or has one replacement.
struct frida_entry {
	GumInterceptor *interceptor;
	void *function;
	GumInvocationListener *listeners[2];
	bool replaced;
};

int frida_listen(struct frida_entry *entry, bool leave,
		 GumInvocationCallback callback, void *data);
int frida_replace(struct frida_entry *entry, void *handler, void *data);
void frida_detach(struct frida_entry *entry);

#ifdef __cplusplus
}
#endif
