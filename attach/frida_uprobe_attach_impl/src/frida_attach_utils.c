#include "frida_attach_utils.hpp"
#include <errno.h>
#include <frida-gum.h>
#ifdef __APPLE__
#include "uprobe.h"
#include <libproc.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

uint64_t bpftime_get_func_ret(uint64_t ctx G_GNUC_UNUSED, uint64_t *value,
			      uint64_t r3 G_GNUC_UNUSED,
			      uint64_t r4 G_GNUC_UNUSED,
			      uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EOPNOTSUPP;
	*value = (uintptr_t)gum_invocation_context_get_return_value(inv);
	return 0;
}

uint64_t bpftime_get_func_arg(uint64_t ctx G_GNUC_UNUSED, uint32_t n,
			      uint64_t *value, uint64_t r4 G_GNUC_UNUSED,
			      uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EINVAL;
	*value = (uintptr_t)gum_cpu_context_get_nth_argument(inv->cpu_context,
							     n);
	return 0;
}

uint64_t bpftime_get_retval(uint64_t ctx G_GNUC_UNUSED,
			    uint64_t r2 G_GNUC_UNUSED,
			    uint64_t r3 G_GNUC_UNUSED,
			    uint64_t r4 G_GNUC_UNUSED,
			    uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EOPNOTSUPP;
	return (uintptr_t)gum_invocation_context_get_return_value(inv);
}

#ifdef __APPLE__
#pragma GCC visibility push(hidden)

struct range_scan {
	uintptr_t target;
	uintptr_t begin;
	uintptr_t end;
	bool *found;
};

static const char *exec_path(char *buf)
{
	if (proc_pidpath(getpid(), buf, PATH_MAX) <= 0)
		buf[0] = '\0';
	return buf;
}

static bool same_file(const char *a, const char *b)
{
	struct stat sa, sb;
	if (!a || !b)
		return false;
	if (strcmp(a, b) == 0)
		return true;
	return stat(a, &sa) == 0 && stat(b, &sb) == 0 &&
	       sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static gboolean scan_range(const GumRangeDetails *details, gpointer user_data)
{
	struct range_scan *s = user_data;
	uintptr_t base = (uintptr_t)details->range->base_address;
	uintptr_t size = (uintptr_t)details->range->size;
	if (s->found) {
		if (s->target >= base && s->target - base < size) {
			*s->found = true;
			return FALSE;
		}
		return TRUE;
	}
	if (base < s->begin)
		s->begin = base;
	if (base + size > s->end)
		s->end = base + size;
	return TRUE;
}

// gum's module lookup matches a full path for the base address but, for range
// enumeration, only the executable name (the basename) is matched; a full path
// yields zero ranges. Try the given name and then the basename so a path from
// an attach spec still resolves.
static void scan_module_ranges(const char *module_name, struct range_scan *s)
{
	char exe[PATH_MAX];
	const char *name =
		(module_name && *module_name) ? module_name : exec_path(exe);
	GumModule *module = gum_process_find_module_by_name(name);
	if (!module) {
		const char *slash = strrchr(name, '/');
		if (slash && slash[1])
			module = gum_process_find_module_by_name(slash + 1);
	}
	if (!module)
		return;
	gum_module_enumerate_ranges(module, GUM_PAGE_READ, scan_range, s);
	g_object_unref(module);
}

void *find_function_addr_by_name(const char *name)
{
	void *ptr = gum_find_function(name);
	if (ptr)
		return ptr;
	return (void *)(uintptr_t)gum_module_find_global_export_by_name(name);
}

void *get_module_base_addr(const char *module_name)
{
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program, so resolve it explicitly.
	char exe[PATH_MAX];
	if (!module_name || !*module_name)
		module_name = exec_path(exe);
	GumModule *module = gum_module_load(module_name, NULL);
	if (!module)
		module = gum_process_find_module_by_name(module_name);
	if (!module)
		return NULL;
	const GumMemoryRange *range = gum_module_get_range(module);
	void *base = range ? (void *)(uintptr_t)range->base_address : NULL;
	g_object_unref(module);
	return base;
}

bool module_contains_address(const char *module_name, uintptr_t address)
{
	bool found = false;
	struct range_scan s = { address, 0, 0, &found };
	scan_module_ranges(module_name, &s);
	return found;
}

uintptr_t module_mapped_extent(const char *module_name)
{
	struct range_scan s = { 0, UINTPTR_MAX, 0, NULL };
	scan_module_ranges(module_name, &s);
	return s.end > s.begin ? s.end - s.begin : 0;
}

void *resolve_function_addr_by_module_offset(const char *module_name,
					     uintptr_t func_offset)
{
	char exe[PATH_MAX];
	const char *resolved = (!module_name || !*module_name ||
				same_file(module_name, exec_path(exe))) ?
				       "" :
				       module_name;
	void *module_base = get_module_base_addr(resolved);
	if (!module_base)
		return NULL;
	uintptr_t base = (uintptr_t)module_base;
	if (func_offset > UINTPTR_MAX - base ||
	    !module_contains_address(resolved, base + func_offset))
		return NULL;
	return (void *)(base + func_offset);
}

bool is_module_mapped(const char *module_name)
{
	if (!module_name || !*module_name)
		return true;
	uint32_t img_cnt = _dyld_image_count();
	for (uint32_t i = 0; i < img_cnt; ++i) {
		if (same_file(module_name, _dyld_get_image_name(i)))
			return true;
	}
	return false;
}

#pragma GCC visibility pop
#endif
