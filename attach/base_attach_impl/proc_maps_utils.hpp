/* SPDX-License-Identifier: MIT
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_ATTACH_PROC_MAPS_UTILS_HPP
#define _BPFTIME_ATTACH_PROC_MAPS_UTILS_HPP
#include <bpftime_attach_rs.h>
#include <optional>
#include <string>
#include <string_view>
namespace bpftime::attach::proc_maps
{
inline std::string take_string(char *p) { std::string s = p ? p : ""; bpftime_attach_rs_free_string(p); return s; }
inline std::string get_executable_path() { return take_string(bpftime_attach_rs_executable_path()); } inline std::string unescape_proc_path(std::string_view s) { return take_string(bpftime_attach_rs_unescape_proc_path(std::string(s).c_str())); }
inline std::optional<std::string> resolve_mapped_module_path(std::string_view name) {
	char *p = bpftime_attach_rs_resolve_mapped_module_path(std::string(name).c_str());
	return p ? std::optional<std::string>(take_string(p)) : std::nullopt;
}
#ifdef __linux__
// Mirror kernel/events/uprobes.c offset_to_vaddr() through the executable VMA.
inline void *resolve_exec_vma_by_file_offset(const std::string &path, uintptr_t offset)
{ return bpftime_attach_rs_resolve_exec_vma_by_file_offset(path.c_str(), offset); }
#endif
} // namespace bpftime::attach::proc_maps
#endif
