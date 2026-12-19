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
bool parse_u64(std::string_view sv, uint64_t &out) noexcept
{
	const auto [ptr, ec] =
		std::from_chars(sv.data(), sv.data() + sv.size(), out);
	return ec == std::errc{} && ptr == sv.data() + sv.size();
}
} // namespace

int trap_attach_private_data::initialize_from_string(const std::string_view &sv)
{
	SPDLOG_DEBUG("Resolving trap attach private data from string {}", sv);
	if (sv.find(':') == std::string_view::npos) {
		uint64_t parsed = 0;
		if (!parse_u64(sv, parsed)) {
			SPDLOG_ERROR("Unable to parse attach target `{}`", sv);
			return -EINVAL;
		}
		addr = parsed;
		module_name.clear();
		return 0;
	}
	auto pos = sv.find_last_of(':');
	if (pos == sv.length() - 1)
		return -EINVAL;
	auto resolved_module = resolve_mapped_module_path(sv.substr(0, pos));
	if (!resolved_module)
		return -ENOENT;
	uint64_t offset = 0;
	if (!parse_u64(sv.substr(pos + 1), offset))
		return -EINVAL;
	addr = (uintptr_t)resolve_function_addr_by_module_offset(
		*resolved_module, static_cast<uintptr_t>(offset));
	module_name = std::move(*resolved_module);
	return 0;
}

std::string trap_attach_private_data::to_string() const
{
	if (module_name.empty())
		return std::to_string(addr);
	return module_name + ":" + std::to_string(addr);
}
