/* SPDX-License-Identifier: MIT
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_UPROBE_ATTACH_UTILS_HPP
#define _BPFTIME_UPROBE_ATTACH_UTILS_HPP
#include "proc_maps_utils.hpp"
#include <bpftime_attach_rs.h>
namespace bpftime::attach
{
inline std::optional<std::string> resolve_mapped_module_path(std::string_view name)
{ return proc_maps::resolve_mapped_module_path(name); }
#ifdef __linux__
inline void *get_module_base_addr(const char *name) { return bpftime_attach_rs_get_module_base_addr(name); }
inline void *resolve_function_addr_by_module_offset(std::string_view name, uintptr_t offset)
{
	// Reject overflow and unmapped gaps before trampoline installation.
	return bpftime_attach_rs_resolve_function_addr_by_module_offset(
		reinterpret_cast<const uint8_t *>(name.data()), name.size(), offset);
}
inline void *find_function_addr_by_name(const char *name) { return bpftime_attach_rs_find_function_addr_by_name(name); }
inline uintptr_t module_mapped_extent(std::string_view name)
{ return bpftime_attach_rs_module_mapped_extent(reinterpret_cast<const uint8_t *>(name.data()), name.size()); }
inline bool module_contains_address(std::string_view name, uintptr_t address)
{ return bpftime_attach_rs_module_contains_address(reinterpret_cast<const uint8_t *>(name.data()), name.size(), address); }
inline bool is_module_mapped(const char *name) { return bpftime_attach_rs_is_module_mapped(name); }
inline void *find_module_export_by_name(const char *module, const char *symbol)
{ return bpftime_attach_rs_find_module_export_by_name(module, symbol); }
#else
void *get_module_base_addr(const char *module_name);
void *resolve_function_addr_by_module_offset(std::string_view, uintptr_t);
void *find_function_addr_by_name(const char *name);
uintptr_t module_mapped_extent(std::string_view module_name);
bool module_contains_address(std::string_view, uintptr_t);
bool is_module_mapped(const char *module_name);
#endif
} // namespace bpftime::attach
#endif
