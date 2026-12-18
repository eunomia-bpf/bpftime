/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "trap_attach_private_data.hpp"
#include "trap_attach_utils.hpp"
#include <cerrno>
#include <charconv>
#include <spdlog/spdlog.h>
#include <string>
#include <utility>

using namespace bpftime::attach::trap;

namespace {
bool parse_unsigned(std::string_view sv, uint64_t &out) noexcept
{
	int base = 10;
	if (sv.size() > 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) {
		sv.remove_prefix(2);
		base = 16;
	}
	const char *end = sv.data() + sv.size();
	auto [ptr, ec] = std::from_chars(sv.data(), end, out, base);
	return ec == std::errc{} && ptr == end;
}
} // namespace

int trap_attach_private_data::initialize_from_string(const std::string_view &sv)
{
	SPDLOG_DEBUG("Resolving trap attach private data from string {}", sv);
	if (sv.find(':') == std::string_view::npos) {
		if (!parse_unsigned(sv, addr)) {
			SPDLOG_ERROR("Unable to parse attach target `{}`", sv);
			return -EINVAL;
		}
		module_name.clear();
		return 0;
	}
	auto pos = sv.find_last_of(':');
	if (pos == sv.length() - 1)
		return -EINVAL;
	auto resolved_module = resolve_mapped_module_path(sv.substr(0, pos));
	if (!resolved_module)
		return -ENOENT;
	if (!parse_unsigned(sv.substr(pos + 1), addr))
		return -EINVAL;
	addr = (uintptr_t)resolve_function_addr_by_module_offset(
		*resolved_module, static_cast<uintptr_t>(addr));
	module_name = std::move(*resolved_module);
	return 0;
}

std::string trap_attach_private_data::to_string() const
{
	if (module_name.empty())
		return std::to_string(addr);
	return module_name + ":" + std::to_string(addr);
}
