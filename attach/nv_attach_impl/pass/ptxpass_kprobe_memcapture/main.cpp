#include "json.hpp"
#include "ptxpass/core.hpp"
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>
#include <regex>
#include <sstream>
#include <ebpf_inst.h>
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
		"Emit a probe per ld/st and push source line text to eBPF stack";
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
	// no local ebpf_inst dependency here; we will pack words when needed

	std::istringstream iss(ptx);
	std::ostringstream out_body;
	std::ostringstream out_funcs;
	std::string line;
	int count = 0;
	// The prologue below copies the PTX text of the instruction onto the
	// eBPF stack and points r1 at it: one 8-byte local-memory store per 8
	// characters, executed by every thread at every probed access. Skip it
	// when no path of the program reads r1.
	const bool push_text =
		ptxpass::ebpf_reads_register_before_write(ebpf_words, 1);
	while (std::getline(iss, line)) {
		out_body << line << '\n';
		if (std::regex_match(line, ld_st_pattern)) {
			count++;
			const ebpf_inst *base_insts =
				reinterpret_cast<const ebpf_inst *>(
					ebpf_words.data());
			std::vector<ebpf_inst> insts_local(
				base_insts, base_insts + ebpf_words.size());
			{
				std::vector<ebpf_inst> prep;
				int32_t total_length =
					((int32_t)line.size() + 1 + 7) / 8 * 8;
				{
					ebpf_inst t{};
					t.opcode = EBPF_OP_STDW;
					t.dst = 10;
					t.src = 0;
					t.offset = -8;
					t.imm = 0;
					prep.push_back(t);
				}
				{
					ebpf_inst t{};
					t.opcode = EBPF_OP_SUB64_IMM;
					t.dst = 10;
					t.src = 0;
					t.offset = 0;
					t.imm = total_length;
					prep.push_back(t);
				}
				{
					ebpf_inst t{};
					t.opcode = EBPF_OP_MOV64_REG;
					t.dst = 1;
					t.src = 10;
					t.offset = 0;
					t.imm = 0;
					prep.push_back(t);
				}
				for (int i = 0; i < (int)line.size(); i += 8) {
					uint64_t curr = 0;
					for (int j = 0;
					     j < 8 &&
					     (j + i) < (int)line.size();
					     j++)
						curr |= ((uint64_t)line[i + j])
							<< (j * 8);
					{
						ebpf_inst t{};
						t.opcode = EBPF_OP_LDDW;
						t.dst = 2;
						t.src = 0;
						t.offset = 0;
						t.imm = (int32_t)(uint32_t)curr;
						prep.push_back(t);
					}
					{
						ebpf_inst t{};
						t.opcode = 0;
						t.dst = 0;
						t.src = 0;
						t.offset = 0;
						t.imm = (int32_t)(uint32_t)(curr >>
									    32);
						prep.push_back(t);
					}
					{
						ebpf_inst t{};
						t.opcode = EBPF_OP_STXDW;
						t.dst = 1;
						t.src = 2;
						t.offset = (int16_t)i;
						t.imm = 0;
						prep.push_back(t);
					}
				}
				if (push_text)
					insts_local.insert(insts_local.begin(),
							   prep.begin(),
							   prep.end());
			}
			const uint64_t *packed_words =
				reinterpret_cast<const uint64_t *>(
					insts_local.data());
			std::vector<uint64_t> packed(
				packed_words,
				packed_words + insts_local.size());
			auto func_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
				packed, "sm_61",
				"__memcapture__" + std::to_string(count), false,
				false);
			if (func_ptx.empty())
				return std::nullopt;
			auto func_name = std::string("__memcapture__") +
					 std::to_string(count);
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
			       (ptx_view.find("ld.") ==
					std::string_view::npos &&
				ptx_view.find("st.") ==
					std::string_view::npos);
		},
		[](const std::string &ptx_text,
		   const runtime_request::RuntimeRequest &req) {
			return patch_memcapture(
				ptx_text, req.get_uint64_ebpf_instructions());
		});
}
