// SPDX-License-Identifier: MIT
#pragma once
#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#ifdef __linux__
#include <dlfcn.h>
#elif __APPLE__
#include <libproc.h>
#include <unistd.h>
#endif

namespace bpftime::attach
{
#ifdef __linux__
#include "uprobe.h"
#else
// Darwin uses Gum for module enumeration and symbol lookup.
namespace proc_maps
{
inline std::string get_executable_path()
{
	char path[PATH_MAX] = {};
	proc_pidpath(getpid(), path, sizeof(path));
	return path;
}
}
void *get_module_base_addr(const char *);
void *find_function_addr_by_name(const char *);
bool is_module_mapped(const char *);
void *resolve_function_addr_by_module_offset(std::string_view, uintptr_t);
uintptr_t module_mapped_extent(std::string_view);
bool module_contains_address(std::string_view, uintptr_t);
#endif

inline std::optional<std::string> resolve_mapped_module_path(std::string_view name)
{
	std::string input(name);
#ifdef __linux__
	char path[PATH_MAX] = {};
	const char *p = bpftime_uprobe_path(input.c_str(), path);
	return p ? std::optional<std::string>(p) : std::nullopt;
#else
	return input;
#endif
}
} // namespace bpftime::attach
