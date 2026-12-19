#include "catch2/catch_test_macros.hpp"
#include "ptxpass/core.hpp"
#include <memory>
#include <optional>
#include <fstream>
#include <iostream>
#include <spdlog/logger.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>
#include <sstream>
#include <string>
#include <vector>
#include <cstring>
#if defined(__linux__)
#include <dlfcn.h>
#include <link.h>
#include "ptxpass_test_paths.hpp"
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace ptxpass;

static inline std::optional<runtime_input::RuntimeInput>
pass_runtime_input_from_string(const std::string &str)
{
	using namespace runtime_input;
	auto input_json =
		nlohmann::json::parse(str.begin(), str.end(), nullptr, false);
	if (input_json.is_discarded() || !input_json.is_object())
		return std::nullopt;
	RuntimeInput runtime_input;
	from_json(input_json, runtime_input);
	return runtime_input;
}

static const std::string MINIMAL_PTX = R"(.version 7.0
.target sm_60
.address_size 64

.visible .entry test_kernel()
{
    ret;
}
)";

static const std::string KERNEL_WITH_BODY = R"(.version 7.0
.target sm_60
.address_size 64

.visible .entry foo()
{
    mov.u32 %r1, 42;
    ret;
}
)";

TEST_CASE("read_all_from_stdin reads from standard input", "[ptxpass_core]")
{
	SECTION("Empty input is handled")
	{
		std::istringstream empty_input("");
		std::cin.rdbuf(empty_input.rdbuf());
		std::string result = read_all_from_stdin();
		REQUIRE(result.empty());
	}
}

TEST_CASE("is_whitespace_only detects whitespace-only strings",
	  "[ptxpass_core]")
{
	REQUIRE(is_whitespace_only(""));
	REQUIRE(is_whitespace_only("   "));
	REQUIRE(is_whitespace_only("\n\t\r"));
	REQUIRE(is_whitespace_only("  \n\t  \r\n  "));
	REQUIRE_FALSE(is_whitespace_only("a"));
	REQUIRE_FALSE(is_whitespace_only("  x  "));
	REQUIRE_FALSE(is_whitespace_only("\nabc\n"));
}

TEST_CASE("get_env retrieves environment variables", "[ptxpass_core]")
{
	std::string path = get_env("PATH");
	REQUIRE_FALSE(path.empty());

	std::string nonexistent = get_env("NONEXISTENT_VAR_12345");
	REQUIRE(nonexistent.empty());
}

TEST_CASE("parse_runtime_input parses JSON input", "[ptxpass_core]")
{
	SECTION("Valid JSON with full_ptx and to_patch_kernel")
	{
		std::string json_input = R"({
  "full_ptx": ".version 7.0\n.target sm_60\n",
  "to_patch_kernel": "test_kernel"
})";
		auto input = pass_runtime_input_from_string(json_input);
		REQUIRE(input.has_value());
		REQUIRE(input->full_ptx == ".version 7.0\n.target sm_60\n");
		REQUIRE(input->to_patch_kernel == "test_kernel");
	}

	SECTION("Invalid JSON returns false")
	{
		std::string invalid_json = "not json at all";
		REQUIRE_FALSE(
			pass_runtime_input_from_string(invalid_json).has_value());
		REQUIRE_FALSE(
			pass_runtime_request_from_string(invalid_json).has_value());
	}
}

TEST_CASE("parse_runtime_request parses full request with ebpf_instructions",
	  "[ptxpass_core]")
{
	SECTION("Valid request with ebpf_instructions")
	{
		std::string json_request = R"({
			"input":{
  "full_ptx": ".version 7.0\n",
  "to_patch_kernel": "foo"
},
  "ebpf_instructions": [{"upper_32bit":0,"lower_32bit":100}, {"upper_32bit":0,"lower_32bit":200}, {"upper_32bit":0,"lower_32bit":300}]
		})";
		auto request = pass_runtime_request_from_string(json_request);
		REQUIRE(request.has_value());
		REQUIRE(request->input.full_ptx == ".version 7.0\n");
		REQUIRE(request->input.to_patch_kernel == "foo");
		REQUIRE(request->ebpf_instructions.size() == 3);
		REQUIRE(request->ebpf_instructions[0].to_uint64() == 100);
		REQUIRE(request->ebpf_instructions[1].to_uint64() == 200);
		REQUIRE(request->ebpf_instructions[2].to_uint64() == 300);
	}
}

TEST_CASE("emit_runtime_output produces JSON output", "[ptxpass_core]")
{
	std::ostringstream oss;
	std::streambuf *old_cout = std::cout.rdbuf(oss.rdbuf());

	emit_runtime_response_and_print("test_ptx_output");

	std::cout.rdbuf(old_cout);

	std::string output = oss.str();
	REQUIRE(output.find("\"output_ptx\"") != std::string::npos);
	REQUIRE(output.find("test_ptx_output") != std::string::npos);
}

TEST_CASE("contains_entry_function detects .visible .entry", "[ptxpass_core]")
{
	REQUIRE(contains_entry_function(MINIMAL_PTX));
	REQUIRE(contains_entry_function(".visible .entry foo()"));
	REQUIRE_FALSE(contains_entry_function(".func bar()"));
	REQUIRE_FALSE(contains_entry_function(""));
}

TEST_CASE("contains_ret_instruction detects ret instruction", "[ptxpass_core]")
{
	REQUIRE(contains_ret_instruction(MINIMAL_PTX));
	REQUIRE(contains_ret_instruction("{\n    ret;\n}"));
	REQUIRE(contains_ret_instruction("{\n\tret;\n}"));
	REQUIRE_FALSE(contains_ret_instruction("no return here"));
}

TEST_CASE("validate_ptx_version checks PTX version", "[ptxpass_core]")
{
	std::string ptx_v7 = ".version 7.0\n.target sm_60\n";
	std::string ptx_v6 = ".version 6.5\n.target sm_60\n";

	REQUIRE(validate_ptx_version(ptx_v7, "6.0"));
	REQUIRE(validate_ptx_version(ptx_v7, "7.0"));
	REQUIRE_FALSE(validate_ptx_version(ptx_v6, "7.0"));
	REQUIRE(validate_ptx_version(ptx_v6, "6.0"));
}

TEST_CASE("validate_input checks input against validation rules",
	  "[ptxpass_core]")
{
	nlohmann::json validation_require_entry = { { "require_entry", true } };
	nlohmann::json validation_require_ret = { { "require_ret", true } };
	nlohmann::json validation_version_min = { { "ptx_version_min",
						    "7.0" } };

	REQUIRE(validate_input(MINIMAL_PTX, validation_require_entry));
	REQUIRE(validate_input(MINIMAL_PTX, validation_require_ret));
	REQUIRE(validate_input(MINIMAL_PTX, validation_version_min));

	std::string no_entry = ".version 7.0\n.func bar() { ret; }\n";
	REQUIRE_FALSE(validate_input(no_entry, validation_require_entry));

	std::string no_ret =
		".version 7.0\n.visible .entry foo() { bra LOOP; }";
	REQUIRE_FALSE(validate_input(no_ret, validation_require_ret));

	std::string old_version =
		".version 6.0\n.visible .entry foo() { ret; }";
	REQUIRE_FALSE(validate_input(old_version, validation_version_min));
}

TEST_CASE("filter_out_version_headers_ptx removes duplicate header lines",
	  "[ptxpass_core]")
{
	std::string input = R"(.version 7.0
.target sm_60
.address_size 64
// comment 1

.visible .entry foo()
{
    ret;
}

.version 7.0
.target sm_60
// comment 2
)";

	std::string filtered = filter_out_version_headers_ptx(input);
	size_t first_version_pos = filtered.find(".version");
	REQUIRE(first_version_pos != std::string::npos);
	size_t second_version_pos =
		filtered.find(".version", first_version_pos + 1);
	REQUIRE(second_version_pos == std::string::npos);

	size_t first_target_pos = filtered.find(".target");
	REQUIRE(first_target_pos != std::string::npos);
	size_t second_target_pos =
		filtered.find(".target", first_target_pos + 1);
	REQUIRE(second_target_pos == std::string::npos);

	REQUIRE(filtered.find(".visible .entry foo()") != std::string::npos);
	REQUIRE(filtered.find("ret;") != std::string::npos);
}

TEST_CASE("find_kernel_body locates kernel boundaries", "[ptxpass_core]")
{
	auto [start, end] = find_kernel_body(KERNEL_WITH_BODY, "foo");
	REQUIRE(start != std::string::npos);
	REQUIRE(end != std::string::npos);
	REQUIRE(start < end);

	std::string section = KERNEL_WITH_BODY.substr(start, end - start);
	REQUIRE(section.find(".visible .entry foo()") != std::string::npos);
	REQUIRE(section.find("mov.u32") != std::string::npos);
	REQUIRE(section.find("ret;") != std::string::npos);

	auto [not_found_start, not_found_end] =
		find_kernel_body(KERNEL_WITH_BODY, "nonexistent");
	REQUIRE(not_found_start == std::string::npos);
	REQUIRE(not_found_end == std::string::npos);
}

#if defined(__linux__)
// Runs one pass on ptx in a child process and returns the wait status. The
// child exits 0 when the pass leaves the PTX unchanged and 1 when it changes
// it; when out_path is given it also writes the output PTX there.
static int run_pass_in_child(const char *path, const std::string &ptx,
			     const char *kernel,
			     const std::vector<uint64_t> &words,
			     const char *out_path = nullptr)
{
	pid_t pid = fork();
	if (pid != 0) {
		int status = 0;
		if (pid < 0 || waitpid(pid, &status, 0) != pid)
			return -1;
		return status;
	}

#if defined(__GLIBC__)
	void *handle = dlmopen(LM_ID_NEWLM, path, RTLD_NOW | RTLD_LOCAL);
#else
	void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
	if (handle == nullptr)
		_exit(2);
	using process_input_fn = int (*)(const char *, int, char *);
	auto process_input = reinterpret_cast<process_input_fn>(
		dlsym(handle, "process_input"));
	if (process_input == nullptr)
		_exit(3);

	ptxpass::runtime_request::RuntimeRequest request;
	request.input.full_ptx = ptx;
	request.input.to_patch_kernel = kernel;
	request.set_ebpf_instructions(words);
	nlohmann::json input = request;
	std::vector<char> output(1 << 20);
	if (process_input(input.dump().c_str(), static_cast<int>(output.size()),
			  output.data()) != ptxpass::ExitCode::Success)
		_exit(4);
	auto response_json = nlohmann::json::parse(output, nullptr, false);
	if (response_json.is_discarded() || !response_json.is_object())
		_exit(5);
	auto response =
		response_json.get<ptxpass::runtime_response::RuntimeResponse>();
	if (out_path != nullptr)
		std::ofstream(out_path) << response.output_ptx;
	_exit(response.modified || response.output_ptx != ptx);
}

TEST_CASE("PTX passes skip eBPF compilation for missing kernels", "[ptxpass]")
{
	for (const char *path :
	     { BPFTIME_KPROBE_ENTRY_PASS, BPFTIME_KRETPROBE_PASS }) {
		CAPTURE(path);
		int status = run_pass_in_child(
			path, MINIMAL_PTX, "missing_kernel", { UINT64_MAX });
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
	}
}

static std::string make_runtime_metadata_json(const std::string &kernel,
					      const std::vector<uint64_t> &words)
{
	ptxpass::runtime_request::RuntimeRequest req;
	req.input.to_patch_kernel = kernel;
	req.set_ebpf_instructions(words);
	nlohmann::json json;
	ptxpass::runtime_request::to_json(json, req);
	json["input"].erase("full_ptx");
	return json.dump();
}

static int run_v2_pass_checks(const char *path, const std::string &modified_ptx)
{
	pid_t pid = fork();
	if (pid != 0) {
		int status = 0;
		if (pid < 0 || waitpid(pid, &status, 0) != pid)
			return -1;
		return status;
	}

#if defined(__GLIBC__)
	void *handle = dlmopen(LM_ID_NEWLM, path, RTLD_NOW | RTLD_LOCAL);
#else
	void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
	if (handle == nullptr)
		_exit(2);
	auto process_input_v2 = reinterpret_cast<ptxpass::process_input_v2_fn>(
		dlsym(handle, "process_input_v2"));
	if (process_input_v2 == nullptr)
		_exit(3);

	{
		auto meta = make_runtime_metadata_json("missing_kernel",
						       { UINT64_MAX });
		char sentinel[16];
		std::memset(sentinel, 0x5a, sizeof(sentinel));
		size_t written = 12345;
		int status = process_input_v2(
			MINIMAL_PTX.data(), MINIMAL_PTX.size(),
			meta.data(), meta.size(), sentinel, sizeof(sentinel),
			&written);
		if (status != ptxpass::PtxPassV2Status::PTXPASS_V2_UNMODIFIED ||
		    written != 0)
			_exit(4);
		for (char byte : sentinel) {
			if (byte != 0x5a)
				_exit(5);
		}
	}

	for (const char *bad_meta :
	     { "{not json", "[]", "null",
	       R"({"input":[],"ebpf_instructions":[]})",
	       R"({"input":{},"ebpf_instructions":{}})",
	       R"({"input":{"to_patch_kernel":42},"ebpf_instructions":[]})",
	       R"({"input":{"full_ptx":1},"ebpf_instructions":[]})",
	       R"({"input":{"to_patch_kernel":"foo"},"ebpf_instructions":[{"upper_32bit":-1,"lower_32bit":0}]})",
	       R"({"input":{"to_patch_kernel":"foo"},"ebpf_instructions":[{"upper_32bit":4294967296,"lower_32bit":0}]})",
	       R"({"input":{"to_patch_kernel":"foo"},"ebpf_instructions":[{"upper_32bit":0}]})" }) {
		size_t written = 12345;
		int status = process_input_v2(
			modified_ptx.data(), modified_ptx.size(), bad_meta,
			std::strlen(bad_meta), nullptr, 0, &written);
		if (status != -ptxpass::ExitCode::InputError || written != 0)
			_exit(6);
	}

	using process_input_legacy_fn = int (*)(const char *, int, char *);
	auto process_input = reinterpret_cast<process_input_legacy_fn>(
		dlsym(handle, "process_input"));
	if (process_input == nullptr)
		_exit(7);
	std::vector<uint64_t> words = { 0xb7, 0x95 };
	ptxpass::runtime_request::RuntimeRequest request;
	request.input.full_ptx = modified_ptx;
	request.input.to_patch_kernel = "foo";
	request.set_ebpf_instructions(words);
	nlohmann::json legacy_input = request;
	std::vector<char> legacy_output(4 << 20);
	if (process_input(legacy_input.dump().c_str(),
			  static_cast<int>(legacy_output.size()),
			  legacy_output.data()) != ptxpass::ExitCode::Success)
		_exit(8);
	auto legacy_response =
		nlohmann::json::parse(legacy_output.data())
			.get<ptxpass::runtime_response::RuntimeResponse>();
	if (!legacy_response.modified)
		_exit(9);

	auto meta = make_runtime_metadata_json("foo", words);
	char tiny[8];
	std::memset(tiny, 0x5a, sizeof(tiny));
	size_t written = 0;
	int status = process_input_v2(
		modified_ptx.data(), modified_ptx.size(), meta.data(),
		meta.size(), tiny, sizeof(tiny), &written);
	if (status != ptxpass::PtxPassV2Status::PTXPASS_V2_BUFFER_TOO_SMALL ||
	    written != legacy_response.output_ptx.size() ||
	    written <= sizeof(tiny) || tiny[0] != 0x5a)
		_exit(10);
	std::vector<char> v2_output(written);
	written = 0;
	status = process_input_v2(
		modified_ptx.data(), modified_ptx.size(), meta.data(),
		meta.size(), v2_output.data(), v2_output.size(), &written);
	if (status != ptxpass::PtxPassV2Status::PTXPASS_V2_MODIFIED ||
	    written != legacy_response.output_ptx.size() ||
	    std::memcmp(v2_output.data(), legacy_response.output_ptx.data(),
			written) != 0)
		_exit(11);
	_exit(0);
}

TEST_CASE("PTX pass v2 ABI matches v1 and handles metadata and sizing",
	  "[ptxpass]")
{
	std::string memcapture_ptx = KERNEL_WITH_BODY;
	const std::string marker = "    mov.u32 %r1, 42;";
	const auto marker_pos = memcapture_ptx.find(marker);
	REQUIRE(marker_pos != std::string::npos);
	memcapture_ptx.replace(
		marker_pos, marker.size(),
		"    ld.global.u32 %r1, [%rd1];\n    st.global.u32 [%rd2], %r1;");
	const char *paths[] = { BPFTIME_KPROBE_ENTRY_PASS,
				BPFTIME_KRETPROBE_PASS,
				BPFTIME_KPROBE_MEMCAPTURE_PASS };
	const std::string *inputs[] = { &KERNEL_WITH_BODY, &KERNEL_WITH_BODY,
					&memcapture_ptx };
	for (size_t i = 0; i < 3; ++i) {
		CAPTURE(paths[i]);
		int status = run_v2_pass_checks(paths[i], *inputs[i]);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
	}
}
#endif

TEST_CASE("AttachPointMatcher matches attach points", "[ptxpass_core]")
{
	attach_points::AttachPoints points;
	points.includes = { "kprobe/.*", "kretprobe/.*" };
	points.excludes = { "kprobe/do_not_match" };

	AttachPointMatcher matcher(points);

	REQUIRE(matcher.matches("kprobe/foo"));
	REQUIRE(matcher.matches("kprobe/bar_123"));
	REQUIRE(matcher.matches("kretprobe/baz"));
	REQUIRE_FALSE(matcher.matches("kprobe/do_not_match"));
	REQUIRE_FALSE(matcher.matches("uprobe/something"));
}

TEST_CASE("JsonConfigLoader loads config from file", "[ptxpass_core]")
{
	std::string temp_config_path = "/tmp/test_ptxpass_config.json";
	std::ofstream ofs(temp_config_path);
	ofs << R"({
  "attach_points": {
    "includes": ["kprobe/.*"],
    "excludes": []
  },
  "parameters": {
    "save_strategy": "minimal"
  },
  "validation": {
    "require_entry": true
  },
  "name":"test",
  "description":"test",
  "attach_type":1001
})";
	ofs.close();

	auto cfg = load_pass_config_from_file(temp_config_path);
	REQUIRE(cfg.has_value());
	REQUIRE(cfg->attach_points.includes.size() == 1);
	REQUIRE(cfg->attach_points.includes[0] == "kprobe/.*");
	REQUIRE(cfg->attach_points.excludes.empty());
	REQUIRE(cfg->validation["require_entry"].get<bool>());

	std::remove(temp_config_path.c_str());
}

TEST_CASE("compile_ebpf_to_ptx_from_words compiles eBPF to PTX",
	  "[ptxpass_core]")
{
	std::vector<uint64_t> nop_ebpf = { 0x0000000000000095ULL };

	std::string ptx = compile_ebpf_to_ptx_from_words(
		nop_ebpf, "sm_60", "__probe__", true, false);

	REQUIRE_FALSE(ptx.empty());
	REQUIRE(ptx.find("ret") != std::string::npos);
}

TEST_CASE("log_transform_stats emits stats through spdlog",
	  "[ptxpass_core]")
{
	std::ostringstream oss;
	auto old_logger = spdlog::default_logger();
	auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(oss);
	auto logger = std::make_shared<spdlog::logger>("ptxpass_test", sink);
	logger->set_level(spdlog::level::info);
	spdlog::set_default_logger(logger);

	log_transform_stats("test_pass", 5, 1024, 2048);
	logger->flush();
	spdlog::set_default_logger(old_logger);

	std::string output = oss.str();
	REQUIRE(output.find("test_pass") != std::string::npos);
	REQUIRE(output.find("matched=5") != std::string::npos);
	REQUIRE(output.find("in=1024") != std::string::npos);
	REQUIRE(output.find("out=2048") != std::string::npos);
}

TEST_CASE("PassConfig default includes and excludes work correctly",
	  "[ptxpass_core][integration]")
{
	SECTION("kprobe_entry default config")
	{
		pass_config::PassConfig cfg;
		cfg.attach_points.includes = { "^kprobe/.*$" };
		cfg.attach_points.excludes = { "^kprobe/__memcapture$" };

		AttachPointMatcher matcher(cfg.attach_points);

		REQUIRE(matcher.matches("kprobe/test"));
		REQUIRE(matcher.matches("kprobe/sys_read"));
		REQUIRE_FALSE(matcher.matches("kprobe/__memcapture"));
		REQUIRE_FALSE(matcher.matches("kretprobe/test"));
	}

	SECTION("kretprobe default config")
	{
		pass_config::PassConfig cfg;
		cfg.attach_points.includes = { "^kretprobe/.*$" };

		AttachPointMatcher matcher(cfg.attach_points);

		REQUIRE(matcher.matches("kretprobe/test"));
		REQUIRE(matcher.matches("kretprobe/sys_read"));
		REQUIRE_FALSE(matcher.matches("kprobe/test"));
	}

	SECTION("memcapture default config")
	{
		pass_config::PassConfig cfg;
		cfg.attach_points.includes = { "^kprobe/__memcapture$" };

		AttachPointMatcher matcher(cfg.attach_points);

		REQUIRE(matcher.matches("kprobe/__memcapture"));
		REQUIRE_FALSE(matcher.matches("kprobe/test"));
		REQUIRE_FALSE(matcher.matches("kretprobe/__memcapture"));
	}
}

TEST_CASE("End-to-end JSON workflow with empty eBPF",
	  "[ptxpass_core][integration]")
{
	std::string json_input = R"({
  "input":{"full_ptx": ".version 7.0\n.target sm_60\n.visible .entry test() {\n  ret;\n}",
  "to_patch_kernel": "test"},
  "ebpf_instructions": []
})";

	SECTION("parse_runtime_request handles minimal JSON")
	{
		auto request = pass_runtime_request_from_string(json_input);
		REQUIRE(request.has_value());
		REQUIRE(request->input.full_ptx.find(".version 7.0") !=
			std::string::npos);
		REQUIRE(request->input.to_patch_kernel == "test");
		REQUIRE(request->ebpf_instructions.empty());
	}

	SECTION("validation passes for minimal valid PTX")
	{
		nlohmann::json validation = { { "require_entry", true },
					      { "require_ret", true } };

		std::string ptx =
			".version 7.0\n.target sm_60\n.visible .entry test() {\n    ret;\n}";
		REQUIRE(validate_input(ptx, validation));
	}
}

TEST_CASE("compile_ebpf_to_ptx_from_words handles exit instruction",
	  "[ptxpass_core][integration]")
{
	std::vector<uint64_t> exit_only = { 0x0000000000000095ULL };

	std::string result = compile_ebpf_to_ptx_from_words(
		exit_only, "sm_60", "__probe__", true, false);

	REQUIRE_FALSE(result.empty());
	REQUIRE(result.find("ret") != std::string::npos);

	size_t version_count = 0;
	size_t pos = 0;
	while ((pos = result.find(".version", pos)) != std::string::npos) {
		version_count++;
		pos += 8;
	}
	REQUIRE(version_count <= 1);

	size_t target_count = 0;
	pos = 0;
	while ((pos = result.find(".target", pos)) != std::string::npos) {
		target_count++;
		pos += 7;
	}
	REQUIRE(target_count <= 1);
}

// The fixture the removed test_register_guard.cpp only printed: SP/SPL and
// vector register declarations, one body.
static const char *REGISTER_GUARD_FIXTURE = R"(
.func __memcapture__15
{
	.local .align 8 .b8 	__local_depot0[16464];
	.reg .b64 	%SP;
	.reg .b64 	%SPL;
	.reg .b16 	%rs<3>;
	.reg .b64 	%rd<4>;
	mov.u64 	%SPL, __local_depot0;
	cvta.local.u64 	%SP, %SPL;
	ret;
})";

TEST_CASE("register guard saves and restores every declared register",
	  "[ptxpass_core][register_guard]")
{
	auto out = bpftime::attach::add_register_guard_for_ebpf_ptx_func(
		REGISTER_GUARD_FIXTURE);
	// %rs<3> gets three 8-byte slots, %rd<4> four: 7 * 8 = 56.
	REQUIRE(out.find("__ptx_register_save_area[56]") != std::string::npos);
	for (const char *reg : { "%rs0", "%rs1", "%rs2", "%rd0", "%rd1",
				 "%rd2", "%rd3" }) {
		REQUIRE(out.find(std::string("], ") + reg + ";") !=
			std::string::npos);
	}
	// %SP and %SPL address the current frame; restoring them inside the
	// callee would hand the caller a stale local depot.
	REQUIRE(out.find("], %SP;") == std::string::npos);
	REQUIRE(out.find("], %SPL;") == std::string::npos);
}

TEST_CASE("register guard instruments a function whose signature has parameters",
	  "[ptxpass_core][register_guard]")
{
	static const char *with_params = R"(
.visible .func guarded(
	.param .b64 guarded_param_0,
	.param .b64 guarded_param_1
)
{
	.reg .b64 	%rd<2>;
	mov.u64 	%rd1, 7;
	ret;
})";
	auto out = bpftime::attach::add_register_guard_for_ebpf_ptx_func(
		with_params);
	REQUIRE(out.find("__ptx_register_save_area[16]") != std::string::npos);
	REQUIRE(out.find("st.local.u64 [%rd_ptx_instr_addr], %rd0;") !=
		std::string::npos);
	REQUIRE(out.find("ld.local.u64 %rd1, [%rd_ptx_instr_addr];") !=
		std::string::npos);
}

TEST_CASE("ebpf_reads_register_before_write follows eBPF data flow",
	  "[ptxpass_core]")
{
	// r0 = 0; exit
	REQUIRE_FALSE(ebpf_reads_register_before_write(
		{ 0x00000000000000b7ULL, 0x0000000000000095ULL }, 1));
	// r0 = *(u8 *)(r1 + 0); exit
	REQUIRE(ebpf_reads_register_before_write(
		{ 0x0000000000001071ULL, 0x0000000000000095ULL }, 1));
	// r1 = 7; r0 = r1; exit: r1 is written before it is read
	REQUIRE_FALSE(ebpf_reads_register_before_write(
		{ 0x00000007000001b7ULL, 0x00000000000010bfULL,
		  0x0000000000000095ULL },
		1));
	// if r2 == 0 goto +1; r1 = 7; r0 = r1; exit: the jump skips the write
	REQUIRE(ebpf_reads_register_before_write(
		{ 0x0000000000010215ULL, 0x00000007000001b7ULL,
		  0x00000000000010bfULL, 0x0000000000000095ULL },
		1));
	// call 1 reads r1..r5 as arguments
	REQUIRE(ebpf_reads_register_before_write(
		{ 0x0000000100000085ULL, 0x0000000000000095ULL }, 1));
	// r1 = 0 (lddw, two slots); call 1; r0 = r1: the call clobbers r1
	REQUIRE_FALSE(ebpf_reads_register_before_write(
		{ 0x0000000000000118ULL, 0x0000000000000000ULL,
		  0x0000000100000085ULL, 0x00000000000010bfULL,
		  0x0000000000000095ULL },
		1));
	// gotol +1; exit; r0 = r1; exit: JMP32 ja takes its target from imm,
	// so the walk must reach the read at pc 2
	REQUIRE(ebpf_reads_register_before_write(
		{ 0x0000000100000006ULL, 0x0000000000000095ULL,
		  0x00000000000010bfULL, 0x0000000000000095ULL },
		1));
	// r0 = cmpxchg32(r1 + 0, r0, r2); r0 = 0; exit: 32-bit cmpxchg reads r0
	REQUIRE(ebpf_reads_register_before_write({ 0x000000f1000021c3ULL,
						   0x00000000000000b7ULL,
						   0x0000000000000095ULL },
						 0));
}

#if defined(__linux__)
// Runs the memcapture pass on one ld.global line and returns the output PTX.
static std::string run_memcapture_pass(const std::vector<uint64_t> &words)
{
	static const std::string ptx = R"(.version 7.0
.target sm_60
.address_size 64

.visible .entry k(.param .u64 k_param_0)
{
	.reg .b32 	%r<2>;
	.reg .b64 	%rd<2>;
	ld.param.u64 	%rd1, [k_param_0];
	ld.global.u32 	%r1, [%rd1];
	ret;
}
)";
	char path[] = "/tmp/ptxpass-memcapture-XXXXXX";
	int fd = mkstemp(path);
	REQUIRE(fd >= 0);
	close(fd);
	int status = run_pass_in_child(BPFTIME_KPROBE_MEMCAPTURE_PASS, ptx, "k",
				       words, path);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 1);
	std::ifstream ifs(path);
	std::string out((std::istreambuf_iterator<char>(ifs)), {});
	std::remove(path);
	return out;
}

TEST_CASE(
	"memcapture pushes the instruction text only for programs that read it",
	"[ptxpass][memcapture]")
{
	SECTION("a program that never reads r1 gets no text stores")
	{
		auto out = run_memcapture_pass(
			{ 0x00000000000000b7ULL, 0x0000000000000095ULL });
		REQUIRE(out.find("call __memcapture__1;") != std::string::npos);
		REQUIRE(out.find("st.u64") == std::string::npos);
	}
	SECTION("a program that reads r1 still sees the instruction text")
	{
		auto out = run_memcapture_pass(
			{ 0x0000000000001071ULL, 0x0000000000000095ULL });
		REQUIRE(out.find("call __memcapture__1;") != std::string::npos);
		REQUIRE(out.find("st.u64") != std::string::npos);
	}
}
#endif
