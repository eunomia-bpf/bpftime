// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <dlfcn.h>

#ifdef __cplusplus
extern "C" {
#endif
#pragma GCC visibility push(hidden)
void *get_module_base_addr(const char *);
void *bpftime_local_symbol(const char *);
static inline void *find_function_addr_by_name(const char *name)
{
	void *p = name ? dlsym(RTLD_DEFAULT, name) : 0;
	return p || !name ? p : bpftime_local_symbol(name);
}
void *find_module_export_by_name(const char *, const char *);
static inline bool is_module_mapped(const char *name)
{
	return !name || !*name || get_module_base_addr(name);
}
void *resolve_function_addr_by_module_offset(const char *, uintptr_t);
uintptr_t module_mapped_extent(const char *);
bool module_contains_address(const char *, uintptr_t);
// Returns the input, a path in the caller's PATH_MAX buffer, or NULL.
const char *bpftime_uprobe_path(const char *, char *);
#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif
