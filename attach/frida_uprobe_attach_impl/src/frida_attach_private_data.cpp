#include "frida_attach_utils.hpp"
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <frida_attach_private_data.hpp>
#include <spdlog/spdlog.h>
#include <string_view>
using namespace bpftime::attach;

int frida_attach_private_data::initialize_from_string(const std::string_view &sv)
{
	auto parse_u64 = [&](std::string_view s, uint64_t &out) {
		const auto [end, ec] =
			std::from_chars(s.data(), s.data() + s.size(), out);
		return ec == std::errc() && end == s.data() + s.size();
	};
	SPDLOG_DEBUG("Resolving frida attach private data from string {}", sv);
	if (sv.find(':') == std::string_view::npos) {
		if (!parse_u64(sv, addr)) {
			SPDLOG_ERROR("Unable to parse attach target `{}`", sv);
			return -EINVAL;
		}
		SPDLOG_DEBUG("Resolved address {} from string {}", addr, sv);
	} else {
		auto pos = sv.find_last_of(':');
		if (pos == sv.length() - 1) {
			SPDLOG_ERROR(
				"Unable to parse `{}`, offset part cannot be empty",
				sv);
			return -EINVAL;
		}
		auto module_part = sv.substr(0, pos);
		auto offset_part = sv.substr(pos + 1);
		SPDLOG_DEBUG("Module part is `{}`, offset part is `{}`",
			     module_part, offset_part);
		char resolved_module[FRIDA_MAX_MODULE_PATH];
		if (int err = resolve_mapped_module_path(
			    module_part, resolved_module,
			    sizeof(resolved_module));
		    err < 0) {
			SPDLOG_ERROR("Unable to resolve mapped module path `{}`",
				     module_part);
			return err;
		}
		uint64_t offset = 0;
		if (!parse_u64(offset_part, offset)) {
			SPDLOG_ERROR("Unable to parse attach target `{}`", sv);
			return -EINVAL;
		}
		addr = (uintptr_t)resolve_function_addr_by_module_offset(
			resolved_module, static_cast<uintptr_t>(offset));
		if (addr == 0) {
			// Leave unmapped modules retryable instead of binding address 0.
			SPDLOG_DEBUG("Module `{}` is not mapped", module_part);
			return -ENOENT;
		}
		SPDLOG_DEBUG("Resolved address: {:x} from string {}", addr, sv);
		if (std::strlen(resolved_module) + 1 > sizeof(module_name))
			return -ENAMETOOLONG;
		std::strcpy(module_name, resolved_module);
	}

	return 0;
}
