// Minimal core utilities for PTX pass executables
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "json.hpp"
namespace ptxpass
{

namespace attach_points
{
struct AttachPoints {
	std::vector<std::string> includes;
	std::vector<std::string> excludes;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(AttachPoints, includes, excludes);

} // namespace attach_points
namespace pass_config
{
struct PassConfig {
	std::string name;
	std::string description;
	attach_points::AttachPoints attach_points;
	int attach_type;
	nlohmann::json parameters; // optional
	nlohmann::json validation; // optional
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(PassConfig, name, description,
						attach_points, attach_type,
						parameters, validation);
} // namespace pass_config

class AttachPointMatcher {
    public:
	explicit AttachPointMatcher(const attach_points::AttachPoints &points);

	bool matches(const std::string &attachPoint) const;

    private:
	std::vector<std::regex> includeRegexes;
	std::vector<std::regex> excludeRegexes;
};

// Read entire stdin into a string; returns empty string on error
std::string read_all_from_stdin();

// Return true if s is empty or contains only whitespace (space, tab, newlines)
bool is_whitespace_only(const std::string &s);

// Fetch environment variable or empty string if not present
std::string get_env(const char *key);

// Standardized exit codes
enum ExitCode {
	Success = 0,
	ConfigError = 64,
	InputError = 65,
	TransformFailed = 66,
	UnknownError = 70,
};

// Raw-PTX pass ABI v2. Normal outcomes are 0..2; errors are negative
// ExitCode values so they cannot be mistaken for a status.
enum PtxPassV2Status : int {
	PTXPASS_V2_UNMODIFIED = 0,
	PTXPASS_V2_MODIFIED = 1,
	PTXPASS_V2_BUFFER_TOO_SMALL = 2,
};

using process_input_v2_fn = int (*)(const char *ptx, size_t ptx_len,
				    const char *meta_json, size_t meta_len,
				    char *out, size_t out_len,
				    size_t *out_written);

// Runtime I/O (JSON over stdin/stdout)
namespace runtime_input
{
struct RuntimeInput {
	std::string full_ptx;
	std::string to_patch_kernel;
	std::string global_ebpf_map_info_symbol = "map_info";
	std::string ebpf_communication_data_symbol = "constData";
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(RuntimeInput, full_ptx,
						to_patch_kernel,
						global_ebpf_map_info_symbol,
						ebpf_communication_data_symbol);
} // namespace runtime_input

// JSON stdout payload
namespace runtime_response
{
struct RuntimeResponse {
	std::string output_ptx;
	bool modified;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RuntimeResponse, output_ptx, modified);
} // namespace runtime_response

struct EbpfInstructionPair {
	uint32_t upper_32bit;
	uint32_t lower_32bit;
	NLOHMANN_DEFINE_TYPE_INTRUSIVE(EbpfInstructionPair, upper_32bit,
				       lower_32bit);
	uint64_t to_uint64() const
	{
		return ((uint64_t)upper_32bit << 32) | lower_32bit;
	}
	EbpfInstructionPair(uint64_t inst = 0)
	{
		upper_32bit = inst >> 32;
		lower_32bit = inst & 0xffffffff;
	}
};

namespace runtime_request
{
struct RuntimeRequest {
	runtime_input::RuntimeInput input;
	std::vector<EbpfInstructionPair> ebpf_instructions;
	std::vector<uint64_t> get_uint64_ebpf_instructions() const
	{
		std::vector<uint64_t> result;
		for (const auto &inst : ebpf_instructions)
			result.push_back(inst.to_uint64());
		return result;
	}
	void set_ebpf_instructions(const std::vector<uint64_t> &words)
	{
		ebpf_instructions.clear();
		for (auto item : words) {
			ebpf_instructions.emplace_back(item);
		}
	}
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RuntimeRequest, input, ebpf_instructions);
} // namespace runtime_request

// Validation helpers
bool validate_input(const std::string &input, const nlohmann::json &validation);
bool contains_entry_function(const std::string &input);
bool contains_ret_instruction(const std::string &input);
bool validate_ptx_version(const std::string &input,
			  const std::string &minVersion);

// Shared utilities for PTX passes (refactored from legacy code)
// Filter out duplicate/irrelevant PTX headers
// (version/target/address_size/comments)
std::string filter_out_version_headers_ptx(const std::string &input);

// Compile eBPF (64-bit words encoding) to PTX function text (optionally target
// SM)
std::string compile_ebpf_to_ptx_from_words(
	const std::vector<uint64_t> &words, const std::string &target_sm,
	const std::string &func_name,
	bool add_register_guard_and_filter_version_headers,
	bool with_arguments);
std::string filter_compiled_ptx_for_ebpf_program(std::string input);
// True if some path through the eBPF program reads register reg (0-10)
// before writing it, i.e. the program uses the value the caller placed there.
bool ebpf_reads_register_before_write(const std::vector<uint64_t> &words,
				      int reg);
// Find kernel body range [begin, end) for a given kernel name using .visible
// .entry and brace depth Returns pair(begin,end); if not found, returns
// {std::string::npos, std::string::npos}
std::pair<size_t, size_t> find_kernel_body(const std::string &ptx,
					   const std::string &kernel);

// Emit simple stats to stderr (pass name, matched count, in/out sizes)
void log_transform_stats(const char *pass_name, int matched, size_t bytes_in,
			 size_t bytes_out);

static inline void emit_runtime_response_and_print(const std::string &str)
{
	using namespace runtime_response;
	RuntimeResponse output;
	nlohmann::json output_json;
	output.output_ptx = str;
	to_json(output_json, output);
	std::cout << output_json.dump();
}

static inline std::string
emit_runtime_response_and_return(const std::string &str, bool modified)
{
	using namespace runtime_response;
	RuntimeResponse output;
	nlohmann::json output_json;
	output.output_ptx = str;
	output.modified = modified;
	to_json(output_json, output);
	return output_json.dump();
}

static inline std::optional<pass_config::PassConfig>
parse_pass_config_from_string(std::string_view raw,
			      nlohmann::json *raw_json_out = nullptr)
{
	auto j = nlohmann::json::parse(raw.begin(), raw.end(), nullptr, false);
	if (j.is_discarded() || !j.is_object())
		return std::nullopt;
	pass_config::PassConfig out{};
	auto str_vec = [](const nlohmann::json &o, const char *k,
			  std::vector<std::string> &dst) {
		auto it = o.find(k);
		if (it == o.end() || !it->is_array())
			return false;
		dst.clear();
		for (const auto &v : *it) {
			if (!v.is_string())
				return false;
			dst.push_back(v.get_ref<const std::string &>());
		}
		return true;
	};
	if (auto it = j.find("name"); it != j.end() && it->is_string())
		out.name = it->get_ref<const std::string &>();
	if (auto it = j.find("description"); it != j.end() && it->is_string())
		out.description = it->get_ref<const std::string &>();
	if (auto it = j.find("attach_type");
	    it != j.end() && it->is_number_integer())
		out.attach_type = it->get<int>();
	if (auto it = j.find("attach_points");
	    it != j.end() && it->is_object()) {
		if (!str_vec(*it, "includes", out.attach_points.includes) ||
		    !str_vec(*it, "excludes", out.attach_points.excludes))
			return std::nullopt;
	}
	if (auto it = j.find("parameters"); it != j.end())
		out.parameters = *it;
	if (auto it = j.find("validation"); it != j.end())
		out.validation = *it;
	if (raw_json_out)
		*raw_json_out = std::move(j);
	return out;
}

static inline std::optional<pass_config::PassConfig>
load_pass_config_from_file(const std::filesystem::path &path)
{
	std::ifstream ifs(path);
	if (!ifs)
		return std::nullopt;
	std::string content((std::istreambuf_iterator<char>(ifs)),
			    std::istreambuf_iterator<char>());
	return parse_pass_config_from_string(content);
}

static inline std::optional<runtime_request::RuntimeRequest>
pass_runtime_request_from_string(std::string_view str)
{
	if (str.empty())
		return std::nullopt;
	auto j = nlohmann::json::parse(str.begin(), str.end(), nullptr, false);
	if (j.is_discarded() || !j.is_object())
		return std::nullopt;
	auto in_it = j.find("input");
	auto insns_it = j.find("ebpf_instructions");
	if (in_it == j.end() || !in_it->is_object() ||
	    insns_it == j.end() || !insns_it->is_array())
		return std::nullopt;
	runtime_request::RuntimeRequest out;
	auto get_str = [&](const char *k, std::string &dst) {
		auto it = in_it->find(k);
		if (it == in_it->end())
			return true;
		if (!it->is_string())
			return false;
		dst = it->get_ref<const std::string &>();
		return true;
	};
	if (!get_str("full_ptx", out.input.full_ptx) ||
	    !get_str("to_patch_kernel", out.input.to_patch_kernel) ||
	    !get_str("global_ebpf_map_info_symbol",
		     out.input.global_ebpf_map_info_symbol) ||
	    !get_str("ebpf_communication_data_symbol",
		     out.input.ebpf_communication_data_symbol))
		return std::nullopt;
	auto read_u32 = [](const nlohmann::json &value, uint32_t &dst) {
		if (!value.is_number_unsigned())
			return false;
		const auto n =
			value.get_ref<const nlohmann::json::number_unsigned_t &>();
		if (n > std::numeric_limits<uint32_t>::max())
			return false;
		dst = static_cast<uint32_t>(n);
		return true;
	};
	out.ebpf_instructions.reserve(insns_it->size());
	for (const auto &item : *insns_it) {
		if (!item.is_object())
			return std::nullopt;
		auto hi = item.find("upper_32bit");
		auto lo = item.find("lower_32bit");
		EbpfInstructionPair pair;
		if (hi == item.end() || lo == item.end() ||
		    !read_u32(*hi, pair.upper_32bit) ||
		    !read_u32(*lo, pair.lower_32bit))
			return std::nullopt;
		out.ebpf_instructions.push_back(pair);
	}
	return out;
}

template <typename FastRejectFn, typename TransformFn>
inline int run_process_input_v2(const char *ptx, size_t ptx_len,
				const char *meta_json, size_t meta_len,
				char *out, size_t out_len, size_t *out_written,
				const pass_config::PassConfig &cfg,
				FastRejectFn &&fast_reject,
				TransformFn &&transform)
{
	if (out_written == nullptr)
		return -ExitCode::InputError;
	*out_written = 0;
	if ((ptx == nullptr && ptx_len != 0) || meta_json == nullptr ||
	    meta_len == 0 || (out == nullptr && out_len != 0))
		return -ExitCode::InputError;
	auto req = pass_runtime_request_from_string(
		std::string_view(meta_json, meta_len));
	if (!req)
		return -ExitCode::InputError;
	std::string_view ptx_view =
		ptx != nullptr ? std::string_view(ptx, ptx_len) :
				 std::string_view();
	if (fast_reject(ptx_view, *req))
		return PtxPassV2Status::PTXPASS_V2_UNMODIFIED;
	std::string ptx_text(ptx_view);
	if (!cfg.validation.is_null() && !cfg.validation.empty() &&
	    !validate_input(ptx_text, cfg.validation))
		return -ExitCode::TransformFailed;
	auto result = transform(ptx_text, *req);
	if (!result)
		return -ExitCode::TransformFailed;
	const auto &[output, modified] = *result;
	if (!modified)
		return PtxPassV2Status::PTXPASS_V2_UNMODIFIED;
	if (output.size() > out_len) {
		*out_written = output.size();
		return PtxPassV2Status::PTXPASS_V2_BUFFER_TOO_SMALL;
	}
	if (out != nullptr && !output.empty())
		std::memcpy(out, output.data(), output.size());
	*out_written = output.size();
	return PtxPassV2Status::PTXPASS_V2_MODIFIED;
}
} // namespace ptxpass

namespace bpftime::attach
{
std::string add_register_guard_for_ebpf_ptx_func(const std::string &ptxCode);

}
