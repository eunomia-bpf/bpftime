// SPDX-License-Identifier: MIT
#include "frida_entry.h"
#include "attach_callback.h"
#include "frida_register_conversion.h"
#include <errno.h>

static BPFTIME_ATTACH_TLS_IE __thread GumCpuContext *cpu_context;
static BPFTIME_ATTACH_TLS_IE __thread struct frida_callback *next_callback;

// A callback can detach itself or a later link during this thread's dispatch.
void frida_skip_callback(struct frida_callback *cb)
{
	if (next_callback == cb)
		next_callback = cb->next;
}

size_t frida_backtrace(GumBacktracer *tracer, uint64_t *frames, size_t limit)
{
	// Syscall and tracepoint programs have synthetic registers and no
	// Gum invocation to unwind. No frames is normal for bpf_get_stack.
	if (!cpu_context || !tracer)
		return 0;
	GumReturnAddressArray array;
	gum_backtracer_generate(tracer, cpu_context, &array);
	size_t count = MIN(limit, array.len);
	for (size_t i = 0; i < count; ++i)
		frames[i] = (uintptr_t)array.items[i];
	return count;
}

static void dispatch(GumInvocationContext *ctx, struct frida_callback *cb,
		     void *function, bool leave)
{
	bpftime_pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(ctx->cpu_context, &regs);
	if (!leave)
		cpu_context = ctx->cpu_context;
	uintptr_t previous = current_thread_attach_func_ip;
	for (; cb; cb = next_callback) {
		next_callback = cb->next;
		current_thread_attach_func_ip = (uintptr_t)function;
		cb->invoke(cb->data, &regs);
	}
	current_thread_attach_func_ip = previous;
	if (!leave)
		cpu_context = NULL;
}

static void on_probe(GumInvocationContext *ctx, gpointer data)
{
	if (!bpftime_enter_callback())
		return;
	struct frida_entry *entry = data;
	dispatch(ctx, entry->enter, entry->function, false);
	--current_thread_attach_callback_depth;
}

static void on_leave(GumInvocationContext *ctx, gpointer data)
{
	if (!bpftime_enter_callback())
		return;
	struct frida_entry *entry = data;
	dispatch(ctx, entry->leave, entry->function, true);
	--current_thread_attach_callback_depth;
}

// A zero return value also overrides the original function.
struct override_result {
	uint64_t value;
	bool set;
};

static void set_result(void *data, uint64_t arg G_GNUC_UNUSED, uint64_t value)
{
	*(struct override_result *)data =
		(struct override_result){ value, true };
}

static void *override_handler(void)
{
	GumInvocationContext *ctx = gum_interceptor_get_current_invocation();
	if (bpftime_enter_callback()) {
		struct frida_entry *entry =
			gum_invocation_context_get_replacement_data(ctx);
		struct override_result result = { 0 };
		struct override_return_set_callback saved =
			curr_thread_override_return_callback;
		curr_thread_override_return_callback =
			(struct override_return_set_callback){ set_result,
							       &result };
		dispatch(ctx, entry->override_cb, NULL, false);
		curr_thread_override_return_callback = saved;
		--current_thread_attach_callback_depth;
		if (result.set)
			return (void *)(uintptr_t)result.value;
	}
	void *(*original)(void *, void *, void *, void *, void *) =
		ctx->function;
	return original(gum_invocation_context_get_nth_argument(ctx, 0),
			gum_invocation_context_get_nth_argument(ctx, 1),
			gum_invocation_context_get_nth_argument(ctx, 2),
			gum_invocation_context_get_nth_argument(ctx, 3),
			gum_invocation_context_get_nth_argument(ctx, 4));
}

int frida_listen(struct frida_entry *entry, bool leave)
{
	if (entry->listeners[leave])
		return 0;
	GumInvocationListener *listener =
		leave ? gum_make_call_listener(NULL, on_leave, entry, NULL) :
			gum_make_probe_listener(on_probe, entry, NULL);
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

int frida_replace(struct frida_entry *entry)
{
	GumInterceptor *gum = entry->interceptor;
	GumReplaceOptions options = { .replacement_data = entry };
	gum_interceptor_begin_transaction(gum);
	int err = gum_interceptor_replace(gum, entry->function,
					  override_handler, NULL, &options);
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
