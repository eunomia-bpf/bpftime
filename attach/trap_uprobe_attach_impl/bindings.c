// SPDX-License-Identifier: MIT
// Test-only adapter for the late-loaded module and the native API fixture.
#include <attach_callback.h>
#include <bpftime_pt_regs.h>
#include <uprobe.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

int bpftime_trap_attach(uintptr_t, int, uintptr_t, int, void *);
int bpftime_trap_detach(uintptr_t, uintptr_t, int, bool *);
void bpftime_trap_retire(uintptr_t, uintptr_t, const void *);
int bpftime_uprobe_target(const char *, char *, void **);

typedef int (*run_fn)(void *, uint64_t, uint64_t, uint64_t, size_t, uint64_t *);
struct probe {
	// bpftime_attach_base::trap::Call
	int (*invoke)(void *, void *, size_t, uint64_t *);
	void *data;
	size_t size;

	struct probe *next;
	void *addr, *ctx;
	int id, kind;
	run_fn run;
	void (*release)(void *);
	bool direct, deferred;
};
struct manager {
	struct probe *head;
	int next_id;
};

struct manager *open_manager(void) { return calloc(1, sizeof(struct manager)); }

static void drop(struct probe *p)
{
	p->release(p->ctx);
	free(p);
}

static int invoke(void *data, void *mem, size_t size, uint64_t *result)
{
	struct probe *p = data;
	bpftime_pt_regs *r = mem;
	current_signal_callback = data;
	int rc = p->run(p->ctx, PT_REGS_PARM1(r), PT_REGS_PARM2(r),
			PT_REGS_RC(r), size, p->direct ? NULL : result);
	current_signal_callback = NULL;
	if (p->deferred)
		drop(p);
	return rc;
}

int add_probe(struct manager *m, void *addr, int kind, run_fn run, void *ctx,
	      void (*release)(void *), const char *spec)
{
	int rc = 0;
	if (current_signal_callback)
		rc = -ENOTSUP;
	else if (!m || !run)
		rc = -EINVAL;
	else if (spec && !addr) {
		char path[PATH_MAX];
		rc = bpftime_uprobe_target(spec, path, &addr);
		if (!rc && kind != 6 && kind != 7 && kind != 1008 && kind != 1009)
			rc = -ENOTSUP;
	}
	if (rc) {
		release(ctx);
		return rc;
	}

	struct probe *p = malloc(sizeof(*p));
	if (!p) {
		release(ctx);
		return -ENOMEM;
	}
	*p = (struct probe){ invoke, p, sizeof(bpftime_pt_regs), m->head, addr,
			     ctx, ++m->next_id, kind, run, release, !spec, false };
	rc = bpftime_trap_attach((uintptr_t)m, p->id, (uintptr_t)addr, kind, p);
	if (rc >= 0)
		m->head = p;
	else
		drop(p);
	return rc;
}

static int detach(struct manager *m, void *addr, int id, bool closing)
{
	void *active = current_signal_callback;
	bool removed = false;
	int rc = active ? -ENOTSUP :
		bpftime_trap_detach((uintptr_t)m, (uintptr_t)addr, id, &removed);
	if (!removed) {
		if (!closing)
			return rc;
		bpftime_trap_retire((uintptr_t)m, (uintptr_t)addr, active);
	}
	struct probe **link = &m->head;
	while (*link) {
		struct probe *p = *link;
		if (p->addr != addr || (id && p->id != id)) {
			link = &p->next;
			continue;
		}
		*link = p->next;
		// Self-teardown must keep the current callback alive until it returns.
		if (p == active)
			p->deferred = true;
		else
			drop(p);
	}
	return rc;
}

int remove_id(struct manager *m, int id)
{
	for (struct probe *p = m->head; p; p = p->next)
		if (p->id == id)
			return detach(m, p->addr, id, false);
	return -ENOENT;
}

int remove_site(struct manager *m, void *addr)
{
	return detach(m, addr, 0, false);
}

void close_manager(struct manager *m)
{
	while (m->head)
		detach(m, m->head->addr, 0, true);
	free(m);
}

void visit(struct manager *m, void (*fn)(int, void *, int))
{
	for (struct probe *p = m->head; p; p = p->next)
		fn(p->id, p->addr, p->kind);
}

uint64_t set_result(uint64_t value)
{
	struct override_return_set_callback cb = curr_thread_override_return_callback;
	if (!cb.fn)
		return -EINVAL;
	cb.fn(cb.ctx, 0, value);
	return 0;
}

// Signal-context stack collection is unsupported.
void *stack(struct manager *m) { (void)m; return NULL; }
void *symbol(const char *name) { return find_function_addr_by_name(name); }
void *module_base(const char *name) { return get_module_base_addr(name); }
void *module_symbol(const char *path, const char *name)
{
	return find_module_export_by_name(path, name);
}

bool mapped_path(const char *name, char *out)
{
	const char *path = bpftime_uprobe_path(name, out);
	if (path && path != out)
		snprintf(out, PATH_MAX, "%s", path);
	return path != NULL;
}

int parse_target(const char *spec, uintptr_t *addr, char *module, char *text)
{
	void *pc;
	*module = 0;
	int rc = bpftime_uprobe_target(spec, module, &pc);
	if (!rc) {
		*addr = (uintptr_t)pc;
		snprintf(text, PATH_MAX, "%s%s%" PRIuPTR, module,
			 *module ? ":" : "", *addr);
	}
	return rc;
}
