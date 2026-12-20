// SPDX-License-Identifier: MIT
#include "frida_entry.h"
#include "attach_callback.h"
#include "frida_register_conversion.h"
#include <errno.h>
#include <frida-gum.h>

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

static inline frida_link *load_link(frida_link **p)
{
	return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void dispatch(GumInvocationContext *ctx, frida_entry *entry,
			    unsigned kind)
{
	if (kind != FRIDA_OVERRIDE && !bpftime_enter_callback())
		return;
	bool leave = kind == FRIDA_LEAVE;
	uintptr_t ip = kind == FRIDA_OVERRIDE ? 0 : (uintptr_t)entry->function;
	bpftime_pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(ctx->cpu_context, &regs);
	if (!leave)
		cpu_context = ctx->cpu_context;
	uintptr_t previous = current_thread_attach_func_ip;
	for (frida_link *cb = load_link(&entry->heads[kind]); cb;
	     cb = next_callback) {
		next_callback = load_link(&cb->next);
		current_thread_attach_func_ip = ip;
		cb->invoke(cb, &regs);
	}
	current_thread_attach_func_ip = previous;
	if (!leave)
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
		frida_entry *entry =
			gum_invocation_context_get_replacement_data(ctx);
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

const char *frida_error_name(int err)
{
#define ATTACH_NAME(code) [-GUM_ATTACH_##code] = "GUM_ATTACH_" #code
	static const char *const names[] = {
		ATTACH_NAME(WRONG_SIGNATURE),
		ATTACH_NAME(ALREADY_ATTACHED),
		ATTACH_NAME(POLICY_VIOLATION),
		ATTACH_NAME(WRONG_TYPE),
	};
#undef ATTACH_NAME
	unsigned i = -(unsigned)err;
	return i < G_N_ELEMENTS(names) && names[i] ? names[i] :
						     "GUM_ATTACH_UNKNOWN";
}

void frida_init(frida_manager *m, bool fuzzy)
{
	gum_init_embedded();
	m->gum = gum_interceptor_obtain();
	m->tracer = fuzzy ? gum_backtracer_make_fuzzy() :
			    gum_backtracer_make_accurate();
}

static frida_entry **target(frida_manager *m, const void *addr)
{
	frida_entry **p =
		&m->targets[(uintptr_t)addr % G_N_ELEMENTS(m->targets)];
	while (*p && (*p)->function != addr)
		p = &(*p)->next;
	return p;
}

static frida_link **link_by_id(frida_manager *m, int id)
{
	frida_link **p = &m->links[id % G_N_ELEMENTS(m->links)];
	while (*p && (*p)->id != id)
		p = &(*p)->by_id;
	return p;
}

int frida_prepare(frida_manager *m, void *addr, frida_link *cb)
{
	frida_entry **slot = target(m, addr);
	unsigned kind = cb->kind;
	frida_entry *e = *slot ? *slot : g_try_new0(frida_entry, 1);
	if (!e)
		return -ENOMEM;
	if (*slot && (kind == FRIDA_OVERRIDE || e->replaced))
		return -EEXIST;
	cb->owner = e;
	if (*slot && e->listeners[kind])
		return 0;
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

int frida_bind(frida_manager *m, frida_link *cb, int id)
{
	cb->id = id;
	*link_by_id(m, id) = cb;
	// Keep dispatch ordered and free of type checks.
	frida_link **p = &cb->owner->heads[cb->kind];
	frida_link *link;
	while ((link = load_link(p)))
		p = &link->next;
	__atomic_store_n(p, cb, __ATOMIC_RELEASE);
	return id;
}

static void release(frida_link **slot)
{
	frida_link *cb = *slot;
	*slot = cb->by_id;
	// A callback can detach itself or a later link during dispatch.
	if (next_callback == cb)
		next_callback = load_link(&cb->next);
	cb->destroy(cb);
}

static frida_entry *disarm(frida_manager *m, frida_entry **slot)
{
	frida_entry *e = *slot;
	if (!e)
		return NULL;
	*slot = e->next;
	for (unsigned i = 0; i < G_N_ELEMENTS(e->listeners); ++i) {
		if (e->listeners[i]) {
			gum_interceptor_detach(m->gum, e->listeners[i]);
			g_object_unref(e->listeners[i]);
		}
	}
	// Failed replacements must never revert another owner's hook.
	if (e->replaced)
		gum_interceptor_revert(m->gum, e->function);
	return e;
}

int frida_detach_address(frida_manager *m, const void *addr)
{
	frida_entry *e = disarm(m, target(m, addr));
	if (!e)
		return -ENOENT;
	for (unsigned i = 0; i < G_N_ELEMENTS(e->heads); ++i)
		for (frida_link *cb = load_link(&e->heads[i]), *next; cb;
		     cb = next) {
			next = load_link(&cb->next);
			release(link_by_id(m, cb->id));
		}
	g_free(e);
	return 0;
}

int frida_detach_id(frida_manager *m, int id)
{
	frida_link **slot = link_by_id(m, id);
	frida_link *cb = *slot;
	if (!cb)
		return -ENOENT;
	frida_entry *e = cb->owner;
	frida_link **p = &e->heads[cb->kind];
	frida_link *link;
	while ((link = load_link(p)) != cb)
		p = &link->next;
	__atomic_store_n(p, load_link(&cb->next), __ATOMIC_RELEASE);
	if (!load_link(&e->heads[FRIDA_ENTER]) &&
	    !load_link(&e->heads[FRIDA_LEAVE]) &&
	    !load_link(&e->heads[FRIDA_OVERRIDE]))
		g_free(disarm(m, target(m, e->function)));
	release(slot);
	return 0;
}

void frida_destroy(frida_manager *m)
{
	for (size_t i = 0; i < G_N_ELEMENTS(m->targets); ++i)
		while (m->targets[i])
			g_free(disarm(m, &m->targets[i]));
	g_clear_object(&m->tracer);
	g_object_unref(m->gum);
	for (size_t i = 0; i < G_N_ELEMENTS(m->links); ++i)
		while (m->links[i])
			release(&m->links[i]);
}
