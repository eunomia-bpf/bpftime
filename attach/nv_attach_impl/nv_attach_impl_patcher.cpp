#include "nv_attach_impl.hpp"
#include "ptxpass/core.hpp"
#include "spdlog/spdlog.h"
#include <string>
#include <string_view>
#include <utility>
using namespace bpftime;
using namespace attach;

namespace bpftime::attach
{

namespace {
template <typename Fn>
void for_each_line(std::string_view input, Fn &&fn)
{
	size_t start = 0;
	while (start < input.size()) {
		const auto end = input.find('\n', start);
		if (end == std::string_view::npos) {
			fn(input.substr(start));
			break;
		}
		fn(input.substr(start, end - start));
		start = end + 1;
	}
}
} // namespace

std::string add_semicolon_for_variable_lines(std::string input)
{
	std::string result;
	result.reserve(input.size() + 8);
	for_each_line(input, [&](std::string_view line) {
		result.append(line);
		if ((line.starts_with(".align") ||
		     line.starts_with(".global")) &&
		    !line.ends_with(";") && line.ends_with("}")) {
			result.push_back(';');
			SPDLOG_DEBUG("Patching line: {}", line);
		}
		result.push_back('\n');
	});
	return result;
}

std::string filter_compiled_ptx_for_ebpf_program(std::string input,
						 std::string new_func_name)
{
	return ".func " + new_func_name + " " +
	       ptxpass::filter_compiled_ptx_for_ebpf_program(std::move(input));
}

} // namespace bpftime::attach
