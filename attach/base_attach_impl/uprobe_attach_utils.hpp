// SPDX-License-Identifier: MIT
#pragma once
#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace bpftime::attach
{
#include "uprobe.h"

inline std::optional<std::string>
resolve_mapped_module_path(std::string_view name)
{
	std::string input(name);
#ifdef __linux__
	if (!name.starts_with("/proc/") || name.size() >= PATH_MAX)
		return input;
	// Parsing finishes before the resolver writes the mapped pathname.
	input.resize(PATH_MAX);
	if (!bpftime_uprobe_path(input.c_str(), input.data()))
		return std::nullopt;
	input.resize(std::char_traits<char>::length(input.c_str()));
	return input;
#else
	return input;
#endif
}
} // namespace bpftime::attach
