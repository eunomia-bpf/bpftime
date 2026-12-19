#include "json.hpp"
#include "ptxpass/core.hpp"
#include <cstdio>
#include <cstring>
#include <optional>
#include <ostream>
#include <vector>
#include <iostream>
#include <string>

namespace retprobe_params
{
struct RetprobeParams {
	std::string save_strategy = "minimal"; // "minimal" or "full"
	bool emit_nops_for_alignment = false;
	int pad_nops = 1;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(RetprobeParams, save_strategy,
						emit_nops_for_alignment,
						pad_nops);
} // namespace retprobe_params

static ptxpass::pass_config::PassConfig get_default_config()
{
	ptxpass::pass_config::PassConfig cfg;
	cfg.name = "kretprobe";
	cfg.description = "Inject call before ret/exit for kretprobe/*";
	cfg.attach_points.includes = { "^kretprobe/.*$" };
	cfg.attach_points.excludes = {};
	cfg.parameters = nlohmann::json::object();
	cfg.validation = nlohmann::json::object();
	cfg.attach_type = 9; // kretprobe
	return cfg;
}

static std::optional<std::pair<std::string, bool>>
patch_retprobe(const std::string &ptx, const std::string &kernel,
	       const std::vector<uint64_t> &ebpf_words)
{
	std::string fname = std::string("__retprobe_func__") + kernel;

	auto body = ptxpass::find_kernel_body(ptx, kernel);
	if (body.first == std::string::npos) {
		return std::make_pair(ptx, false);
	}
	auto func_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
		ebpf_words, "sm_61", fname, false, false);
	if (func_ptx.empty())
		return std::nullopt;
	std::string out = ptx;
	std::string section = out.substr(body.first, body.second - body.first);
	// PTX kernels can terminate with either 'ret;' or 'exit;'. Some
	// variants are predicated, e.g. '@%p1 exit;'. Keep the predicate (if
	// any) so the injected call matches the original control-flow.
	// Also handle labels on the same line, e.g. '$L0: ret;'. In that case,
	// keep the label on the injected call so branches still land at the
	// epilogue.
	static std::regex retpat(
		R"((\s*)((?:[\w$\.]+:\s*)?)(@[^\s]+\s+)?((?:ret|exit);))");
	section = std::regex_replace(section, retpat,
				     std::string("$1$2$3call ") + fname +
					     ";\n$1$3$4");
	out.replace(body.first, body.second - body.first, section);
	out = func_ptx + "\n" + out;
	ptxpass::log_transform_stats("kretprobe", 1, ptx.size(), out.size());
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
	if (!validate_input(runtime_request->input.full_ptx, cfg.validation))
		return ExitCode::TransformFailed;
	auto patched = patch_retprobe(
		runtime_request->input.full_ptx,
		runtime_request->input.to_patch_kernel,
		runtime_request->get_uint64_ebpf_instructions());
	if (!patched)
		return ExitCode::TransformFailed;
	const auto &[out, modified] = *patched;
	snprintf(output, length, "%s",
		 emit_runtime_response_and_return(out, modified).c_str());
	return ExitCode::Success;
}

extern "C" int process_input_v2(const char *ptx, size_t ptx_len,
				const char *meta_json, size_t meta_len,
				char *out, size_t out_len, size_t *out_written)
{
	using namespace ptxpass;
	auto cfg = get_default_config();
	return run_process_input_v2(
		ptx, ptx_len, meta_json, meta_len, out, out_len, out_written,
		cfg,
		[](std::string_view ptx_view,
		   const runtime_request::RuntimeRequest &req) {
			return req.ebpf_instructions.empty() ||
			       ptx_view.find(req.input.to_patch_kernel) ==
				       std::string_view::npos;
		},
		[](const std::string &ptx_text,
		   const runtime_request::RuntimeRequest &req) {
			return patch_retprobe(
				ptx_text, req.input.to_patch_kernel,
				req.get_uint64_ebpf_instructions());
		});
}
