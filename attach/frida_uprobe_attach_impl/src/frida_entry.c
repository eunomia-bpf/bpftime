// SPDX-License-Identifier: MIT
#include "frida_entry.h"
#include <errno.h>

int frida_listen(struct frida_entry *entry, bool leave,
		 GumInvocationCallback callback, void *data)
{
	if (entry->listeners[leave])
		return 0;
	GumInvocationListener *listener =
		leave ? gum_make_call_listener(NULL, callback, data, NULL) :
			gum_make_probe_listener(callback, data, NULL);
	if (!listener)
		return -ENOMEM;

	GumInterceptor *gum = entry->interceptor;
	gum_interceptor_begin_transaction(gum);
	int err = gum_interceptor_attach(gum, entry->function, listener, NULL);
	if (err < 0)
		g_object_unref(listener);
	else
		entry->listeners[leave] = listener;
	gum_interceptor_end_transaction(gum);
	return err;
}

int frida_replace(struct frida_entry *entry, void *handler, void *data)
{
	GumInterceptor *gum = entry->interceptor;
	GumReplaceOptions options = { .replacement_data = data };
	gum_interceptor_begin_transaction(gum);
	int err = gum_interceptor_replace(gum, entry->function, handler, NULL,
					  &options);
	entry->replaced = err == GUM_REPLACE_OK;
	gum_interceptor_end_transaction(gum);
	return err;
}

void frida_detach(struct frida_entry *entry)
{
	for (size_t i = 0; i < G_N_ELEMENTS(entry->listeners); ++i) {
		GumInvocationListener *listener = entry->listeners[i];
		if (listener) {
			gum_interceptor_detach(entry->interceptor, listener);
			g_object_unref(listener);
		}
	}
	// Failed replacements must never revert another owner's hook.
	if (entry->replaced)
		gum_interceptor_revert(entry->interceptor, entry->function);
}
