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
#ifdef __linux__
	if (name.starts_with("/proc/") && name.size() < PATH_MAX) {
		// Parse and resolve in the same allocation, even for long names.
		std::string path(PATH_MAX, '\0');
		name.copy(path.data(), name.size());
		if (!bpftime_uprobe_path(path.c_str(), path.data()))
			return std::nullopt;
		path.resize(std::char_traits<char>::length(path.c_str()));
		return path;
	}
#endif
	return std::string(name);
}
} // namespace bpftime::attach
