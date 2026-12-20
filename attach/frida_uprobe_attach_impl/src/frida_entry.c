// SPDX-License-Identifier: MIT
#include "frida_entry.h"
#include "attach_callback.h"
#include "frida_register_conversion.h"
#include <errno.h>
#pragma GCC visibility push(hidden)

// One function shares its entry and return listeners, or has one replacement.
struct frida_entry {
	frida_entry *next;
	void *function;
	GumInvocationListener *listeners[2];
	frida_link *heads[3];
	bool replaced;
};

static BPFTIME_ATTACH_TLS_IE __thread GumCpuContext *cpu_context;
static BPFTIME_ATTACH_TLS_IE __thread frida_link *next_callback;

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

static inline void dispatch(GumInvocationContext *ctx, frida_entry *entry,
			    unsigned kind)
{
	if (kind != FRIDA_OVERRIDE && !bpftime_enter_callback())
		return;
	bpftime_pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(ctx->cpu_context, &regs);
	cpu_context = kind == FRIDA_LEAVE ? NULL : ctx->cpu_context;
	frida_dispatch(entry, kind, &regs, &next_callback,
		       &current_thread_attach_func_ip);
	cpu_context = NULL;
	if (kind != FRIDA_OVERRIDE)
		--current_thread_attach_callback_depth;
}

static void on_probe(GumInvocationContext *ctx, gpointer data)
{
	dispatch(ctx, data, FRIDA_ENTER);
}

static void on_leave(GumInvocationContext *ctx, gpointer data)
{
	dispatch(ctx, data, FRIDA_LEAVE);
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
	int host_error = errno;
	GumInvocationContext *ctx = gum_interceptor_get_current_invocation();
	if (bpftime_enter_callback()) {
		void *entry = gum_invocation_context_get_replacement_data(ctx);
		struct override_result result = { 0 };
		struct override_return_set_callback saved =
			curr_thread_override_return_callback;
		curr_thread_override_return_callback =
			(struct override_return_set_callback){ set_result,
							       &result };
		dispatch(ctx, entry, FRIDA_OVERRIDE);
		curr_thread_override_return_callback = saved;
		--current_thread_attach_callback_depth;
		if (result.set) {
			errno = host_error;
			return (void *)(uintptr_t)result.value;
		}
	}
	void *(*original)(void *, void *, void *, void *, void *) =
		ctx->function;
	void *args[5];
	for (unsigned i = 0; i < G_N_ELEMENTS(args); ++i)
		args[i] = gum_invocation_context_get_nth_argument(ctx, i);
	errno = host_error;
	return original(args[0], args[1], args[2], args[3], args[4]);
}

void frida_init(frida_manager *m, bool fuzzy)
{
	gum_init_embedded();
	m->gum = gum_interceptor_obtain();
	m->tracer = fuzzy ? gum_backtracer_make_fuzzy() :
			    gum_backtracer_make_accurate();
}

int frida_arm(frida_manager *m, frida_entry **slot, void *addr, unsigned kind)
{
	frida_entry *e = *slot ? *slot : g_try_new0(frida_entry, 1);
	if (!e)
		return -ENOMEM;
	if (!*slot)
		e->function = addr;
	GumInterceptor *gum = m->gum;
	int err;
	gum_interceptor_begin_transaction(gum);
	if (kind == FRIDA_OVERRIDE) {
		GumReplaceOptions options = { .replacement_data = e };
		err = gum_interceptor_replace(gum, addr, override_handler, NULL,
					      &options);
		e->replaced = err == GUM_REPLACE_OK;
	} else {
		GumInvocationListener **out = &e->listeners[kind];
		*out = kind == FRIDA_LEAVE ?
			       gum_make_call_listener(NULL, on_leave, e, NULL) :
			       gum_make_probe_listener(on_probe, e, NULL);
		err = *out ? gum_interceptor_attach(gum, addr, *out, NULL) :
			     -ENOMEM;
		if (err < 0)
			g_clear_object(out);
	}
	gum_interceptor_end_transaction(gum);
	if (err == 0)
		*slot = e;
	else if (!*slot)
		g_free(e);
	return err;
}

void frida_release(frida_link *cb)
{
	// A callback can detach itself or a later link during dispatch.
	if (next_callback == cb)
		next_callback = __atomic_load_n(&cb->next, __ATOMIC_ACQUIRE);
	cb->destroy(cb);
}

void frida_disarm(frida_manager *m, frida_entry *e)
{
	for (unsigned i = 0; i < G_N_ELEMENTS(e->listeners); ++i) {
		if (e->listeners[i]) {
			gum_interceptor_detach(m->gum, e->listeners[i]);
			g_object_unref(e->listeners[i]);
		}
	}
	// Failed replacements must never revert another owner's hook.
	if (e->replaced)
		gum_interceptor_revert(m->gum, e->function);
	g_free(e);
}

void frida_destroy(frida_manager *m)
{
	frida_clear(m);
	g_clear_object(&m->tracer);
	g_object_unref(m->gum);
}
#pragma GCC visibility pop
