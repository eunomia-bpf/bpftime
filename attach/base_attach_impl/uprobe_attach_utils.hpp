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
