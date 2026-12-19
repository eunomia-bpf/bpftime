#include "json.hpp"
#include "ptxpass/core.hpp"
#include <cstdio>
#include <cstring>
#include <optional>
#include <vector>
#include <iostream>
#include <string>
namespace entry_params
{
struct EntryParams {
	std::string save_strategy = "minimal"; // "minimal" or "full"
	bool emit_nops_for_alignment = false;
	int pad_nops = 0;
	std::string stub_name;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(EntryParams, save_strategy,
						emit_nops_for_alignment,
						pad_nops, stub_name);

} // namespace entry_params

static entry_params::EntryParams get_default_params()
{
	entry_params::EntryParams params;
	params.save_strategy = "minimal";
	params.emit_nops_for_alignment = false;
	params.pad_nops = 0;
	params.stub_name = "__bpftime_cuda__kernel_trace";
	return params;
}

static ptxpass::pass_config::PassConfig get_default_config()
{
	ptxpass::pass_config::PassConfig cfg;
	cfg.name = "kprobe_entry";
	cfg.description =
		"Instrument PTX at kprobe entry points, excluding __memcapture";
	cfg.attach_points.includes = { "^kprobe/.*$" };
	cfg.attach_points.excludes = { "^kprobe/__memcapture$" };
	// Parameters:
	// - insert_globaltimer: legacy flag to control timestamp injection
	// - stub_name: CUDA device stub used as hook point; calls to this
	//   function will be rewritten to the eBPF-generated probe PTX.
	cfg.parameters = get_default_params();
	cfg.attach_type = 8; // kprobe
	return cfg;
}

static std::optional<std::pair<std::string, bool>>
patch_entry(const std::string &ptx, const std::string &kernel,
	    const std::vector<uint64_t> &ebpf_words,
	    const std::string &stub_name, bool add_register_guard)
{
	if (ebpf_words.empty()) {
		return std::make_pair(ptx, false);
	}
	std::string fname = std::string("__probe_func__") + kernel;
	std::string out = ptx;

	bool patched_stub_calls = false;
	{
		const std::string patterns[] = { "call " + stub_name,
						 "call.uni " + stub_name };
		for (const auto &pat : patterns) {
			size_t pos = 0;
			while ((pos = out.find(pat, pos)) !=
			       std::string::npos) {
				std::string replacement =
					pat.substr(0, pat.find(' ')) + " " +
					fname;
				out.replace(pos, pat.size(), replacement);
				pos += replacement.size();
				patched_stub_calls = true;
			}
		}
	}

	if (patched_stub_calls) {
		auto func_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
			ebpf_words, "sm_61", fname, add_register_guard, false);
		if (func_ptx.empty())
			return std::nullopt;
		out = func_ptx + "\n" + out;
		ptxpass::log_transform_stats("kprobe_entry_stub", 1,
					     ptx.size(), out.size());
		return std::make_pair(out, true);
	}

	auto body = ptxpass::find_kernel_body(ptx, kernel);
	if (body.first == std::string::npos)
		return std::make_pair(ptx, false);
	size_t brace = out.find('{', body.first);
	if (brace == std::string::npos)
		return std::make_pair(ptx, false);
	auto func_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
		ebpf_words, "sm_61", fname, add_register_guard, false);
	if (func_ptx.empty())
		return std::nullopt;
	size_t insertPos = brace + 1;
	if (insertPos < out.size() && out[insertPos] == '\n')
		insertPos++;

	out.insert(insertPos, std::string("\n    call ") + fname + ";\n");
	out = func_ptx + "\n" + out;
	ptxpass::log_transform_stats("kprobe_entry", 1, ptx.size(), out.size());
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
	auto params = get_default_params();
	std::string stub_name = params.stub_name.empty() ?
					"__bpftime_cuda__kernel_trace" :
					params.stub_name;
	bool add_register_guard = params.save_strategy == "full";

	auto runtime_request = pass_runtime_request_from_string(input);
	if (!runtime_request) {
		std::cerr << "Invalid runtime request JSON\n";
		return ExitCode::ConfigError;
	}
	if (!validate_input(runtime_request->input.full_ptx, cfg.validation)) {
		return ExitCode::TransformFailed;
	}
	auto patched = patch_entry(
		runtime_request->input.full_ptx,
		runtime_request->input.to_patch_kernel,
		runtime_request->get_uint64_ebpf_instructions(), stub_name,
		add_register_guard);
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
	auto params = get_default_params();
	const std::string stub_name = params.stub_name.empty() ?
					      "__bpftime_cuda__kernel_trace" :
					      params.stub_name;
	const bool add_register_guard = params.save_strategy == "full";
	return run_process_input_v2(
		ptx, ptx_len, meta_json, meta_len, out, out_len, out_written,
		cfg,
		[&](std::string_view ptx_view,
		    const runtime_request::RuntimeRequest &req) {
			return req.ebpf_instructions.empty() ||
			       (ptx_view.find(stub_name) ==
					std::string_view::npos &&
				ptx_view.find(req.input.to_patch_kernel) ==
					std::string_view::npos);
		},
		[&](const std::string &ptx_text,
		    const runtime_request::RuntimeRequest &req) {
			return patch_entry(
				ptx_text, req.input.to_patch_kernel,
				req.get_uint64_ebpf_instructions(), stub_name,
				add_register_guard);
		});
}
