#ifndef _BPFTIME_FRIDA_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_FRIDA_ATTACH_PRIVATE_DATA_HPP
#include "attach_private_data.hpp"
#include "frida_flat_tables.hpp"
#include <cstdint>
#include <cstring>
namespace bpftime
{
namespace attach
{
// Private data for frida uprobe attach
struct frida_attach_private_data final : public attach_private_data {
    // The address to hook
	uint64_t addr;
    // Saved module name, NUL terminated. Empty means the main executable.
	char module_name[FRIDA_MAX_MODULE_PATH] = {};

	int private_data_kind() const override
	{
		return FRIDA_ATTACH_PRIVATE_DATA_KIND;
	}
    // The input string should be: Either an decimal integer in string format, indicating the function address to hook. Or in format of NAME:OFFSET, where NAME is the module name (empty is ok), OFFSET is the module offset
	int initialize_from_string(const std::string_view &sv) override;
};
} // namespace attach
} // namespace bpftime

#endif
