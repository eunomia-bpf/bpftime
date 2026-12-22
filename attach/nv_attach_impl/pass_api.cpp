// SPDX-License-Identifier: MIT
// Only ptxpass_core owns the pass schema, regular expressions and codegen.
// Returned strings are independent of the C++ objects and freed with free().
#include <ptxpass/core.hpp>
#include <cstring>

using namespace ptxpass;

extern "C" bool nv_pass_matches(const char *config, int type, const char *point)
{
	auto cfg = parse_pass_config_from_string(config);
	return cfg && cfg->attach_type == type &&
	       AttachPointMatcher(cfg->attach_points).matches(point);
}

extern "C" char *nv_pass_request(const char *ptx, const char *kernel,
				 const uint64_t *words, size_t count)
{
	runtime_request::RuntimeRequest req;
	req.input.full_ptx = ptx;
	req.input.to_patch_kernel = kernel;
	req.set_ebpf_instructions({ words, words + count });
	return strdup(nlohmann::json(req).dump().c_str());
}

extern "C" char *nv_pass_response(const char *text, bool *modified)
{
	auto j = nlohmann::json::parse(text, nullptr, false, true);
	if (!j.is_object() || !j.contains("modified") ||
	    !j["modified"].is_boolean() || !j.contains("output_ptx") ||
	    !j["output_ptx"].is_string())
		return nullptr;
	*modified = j["modified"].get<bool>();
	return strdup(j["output_ptx"].get_ref<const std::string &>().c_str());
}

extern "C" char *nv_pass_compile(const uint64_t *words, size_t count,
				 const char *sm)
{
	return strdup(compile_ebpf_to_ptx_from_words(
			      { words, words + count }, sm, "bpf_main", false, false)
			      .c_str());
}
