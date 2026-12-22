#include "json.hpp"
#include "ptxpass/core.hpp"
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>
#include <regex>
#include <sstream>
namespace memcapture_params
{
struct MemcaptureParams {
	int buffer_bytes = 4096;
	int max_segments = 4;
	bool allow_partial = true;
	bool emit_nops_for_alignment = false;
	int pad_nops = 0;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(MemcaptureParams, buffer_bytes,
						max_segments, allow_partial,
						emit_nops_for_alignment,
						pad_nops)

} // namespace memcapture_params

static ptxpass::pass_config::PassConfig get_default_config()
{
	ptxpass::pass_config::PassConfig cfg;
	cfg.name = "kprobe_memcapture";
	cfg.description =
		"Emit a probe per ld/st and push source line text to local memory";
	cfg.attach_points.includes = { "^kprobe/__memcapture$" };
	cfg.attach_points.excludes = {};
	cfg.parameters = nlohmann::json::object();
	cfg.validation = nlohmann::json::object();
	cfg.attach_type = 8; // kprobe
	return cfg;
}

static std::optional<std::pair<std::string, bool>>
patch_memcapture(const std::string &ptx,
		 const std::vector<uint64_t> &ebpf_words)
{
	static std::regex ld_st_pattern(
		R"(^\s*(ld|st)\.(const|global|local|param)?\.(((s|u|b)(8|16|32|64))|b128|(f(16|16x2|32|64))) +(.+), *(.+);\s*$)");

	std::istringstream iss(ptx);
	std::ostringstream out_body;
	std::ostringstream out_funcs;
	std::string line;
	int count = 0;
	// The prologue below copies the PTX text of the instruction onto the
	// local memory and points r1 at it: one 8-byte local-memory store per 8
	// characters, executed by every thread at every probed access. Skip it
	// when no path of the program reads r1.
	const bool push_text =
		ptxpass::ebpf_reads_register_before_write(ebpf_words, 1);
	while (std::getline(iss, line)) {
		out_body << line << '\n';
		if (std::regex_match(line, ld_st_pattern)) {
			count++;
			auto func_name = std::string("__memcapture__") +
					 std::to_string(count);
			auto func_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
				ebpf_words, "sm_61", func_name, false, false,
				push_text ? std::string_view(line) : std::string_view{});
			if (func_ptx.empty())
				return std::nullopt;
			out_funcs << func_ptx << "\n";
			out_body << "call " << func_name << ";\n";
		}
	}
	if (count == 0)
		return std::make_pair(ptx, false);
	auto out = out_funcs.str() + "\n" + out_body.str();
	ptxpass::log_transform_stats("kprobe_memcapture", count, ptx.size(),
				     out.size());
	return std::make_pair(out, true);
}

extern "C" void print_config(int length, char *out)
{
	auto cfg = get_default_config();
	nlohmann::json output_json;
	ptxpass::pass_config::to_json(output_json, cfg);
	snprintf(out, length, "%s", output_json.dump().c_str());
}

extern "C" int process_input(const char *input, int length, char *output)
{
	using namespace ptxpass;
	if (!input || !output || length <= 0)
		return ExitCode::InputError;
	auto cfg = get_default_config();
	auto runtime_request = pass_runtime_request_from_string(input);
	if (!runtime_request) {
		std::cerr << "Invalid runtime request JSON\n";
		return ExitCode::ConfigError;
	}
	if (!validate_input(runtime_request->input.full_ptx, cfg.validation)) {
		return ExitCode::TransformFailed;
	}
	auto patched = patch_memcapture(
		runtime_request->input.full_ptx,
		runtime_request->get_uint64_ebpf_instructions());
	if (!patched)
		return ExitCode::TransformFailed;
	const auto &[out, modified] = *patched;
	snprintf(output, length, "%s",
		 emit_runtime_response_and_return(out, modified).c_str());
	return ExitCode::Success;
}
