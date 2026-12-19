/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
// Private data shared by every userspace uprobe backend. The input string is
// either a decimal integer, the function address to hook, or `MODULE:OFFSET`
// where MODULE is a module path (empty means the main executable) and OFFSET
// is the function's file offset inside that module.
#ifndef _BPFTIME_UPROBE_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_UPROBE_ATTACH_PRIVATE_DATA_HPP

#include "attach_private_data.hpp"
#include "uprobe_attach_utils.hpp"
#include <charconv>
#include <cstdint>
#include <spdlog/spdlog.h>
#include <string>
#include <string_view>
#include <utility>

namespace bpftime
{
namespace attach
{
struct uprobe_attach_private_data final : public attach_private_data {
	// RTTI-free identity tag consumed by check_uprobe_private_data(), so the
	// frida backend can validate the type while building with -fno-rtti.
	static constexpr int PRIVATE_DATA_KIND = 1;
	int private_data_kind() const override
	{
		return PRIVATE_DATA_KIND;
	}
	// The address to hook
	uint64_t addr = 0;
	// Saved module name; empty for a plain decimal address.
	std::string module_name;

	inline int initialize_from_string(const std::string_view &sv) override
	{
		const auto parse_u64 = [](std::string_view s,
					  uint64_t &out) noexcept {
			const auto [ptr, ec] = std::from_chars(
				s.data(), s.data() + s.size(), out);
			return ec == std::errc{} && ptr == s.data() + s.size();
		};
		SPDLOG_DEBUG(
			"Resolving uprobe attach private data from string {}",
			sv);
		if (sv.find(':') == std::string_view::npos) {
			uint64_t parsed = 0;
			if (!parse_u64(sv, parsed)) {
				SPDLOG_ERROR(
					"Unable to parse attach target `{}`",
					sv);
				return -EINVAL;
			}
			addr = parsed;
			module_name.clear();
			return 0;
		}
		auto pos = sv.find_last_of(':');
		if (pos == sv.length() - 1) {
			SPDLOG_ERROR(
				"Unable to parse `{}`, offset part cannot be empty",
				sv);
			return -EINVAL;
		}
		const auto module_part = sv.substr(0, pos);
		const auto offset_part = sv.substr(pos + 1);
		SPDLOG_DEBUG("Module part is `{}`, offset part is `{}`",
			     module_part, offset_part);
		auto resolved_module = resolve_mapped_module_path(module_part);
		if (!resolved_module) {
			SPDLOG_ERROR(
				"Unable to resolve mapped module path `{}`",
				module_part);
			return -ENOENT;
		}
		uint64_t offset = 0;
		if (!parse_u64(offset_part, offset)) {
			SPDLOG_ERROR("Unable to parse attach target `{}`", sv);
			return -EINVAL;
		}
		const uint64_t resolved =
			(uintptr_t)resolve_function_addr_by_module_offset(
				*resolved_module,
				static_cast<uintptr_t>(offset));
		if (resolved == 0) {
			// Leave unmapped modules retryable instead of binding
			// address 0.
			SPDLOG_DEBUG("Module `{}` is not mapped", module_part);
			return -ENOENT;
		}
		addr = resolved;
		module_name = std::move(*resolved_module);
		return 0;
	}

	inline std::string to_string() const override
	{
		if (module_name.empty())
			return std::to_string(addr);
		return module_name + ":" + std::to_string(addr);
	}
};

// Validate an uprobe private-data object and reject specs whose module is not
// mapped. Returns nullptr with *err set on failure.
inline const uprobe_attach_private_data *
check_uprobe_private_data(const attach_private_data &private_data, int *err)
{
	if (private_data.private_data_kind() !=
	    uprobe_attach_private_data::PRIVATE_DATA_KIND) {
		SPDLOG_ERROR(
			"Expected a private data of type uprobe_attach_private_data");
		*err = -EINVAL;
		return nullptr;
	}
	const auto *sub =
		static_cast<const uprobe_attach_private_data *>(&private_data);
	if (!sub->module_name.empty() &&
	    !is_module_mapped(sub->module_name.c_str())) {
		SPDLOG_INFO(
			"Unable to attach: module name {} doesn't exist in current process's memory maps",
			sub->module_name);
		*err = -EINVAL;
		return nullptr;
	}
	return sub;
}
} // namespace attach
} // namespace bpftime

#endif
