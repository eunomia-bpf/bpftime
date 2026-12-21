#include "ebpf-vm.h"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include <bpftime_logger.hpp>
#include "bpf_attach_ctx.hpp"
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include <argparse/argparse.hpp>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <bpf/libbpf.h>
#include <bpftime_shm_internal.hpp>
#include <cstddef>
#include <variant>
#include <vector>
#include <llvmbpf.hpp>

extern "C" bpftime::llvmbpf_vm *bpftime_llvm_instance(const ebpf_vm *);

extern "C" int _libbpf_print(libbpf_print_level level, const char *fmt,
			     va_list ap)
{
	char buf[2048];
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	int ret = vsnprintf(buf, sizeof(buf), fmt, ap);
#pragma GCC diagnostic pop
	std::string out(buf);
	if (out.back() == '\n')
		out.pop_back();
	if (level == LIBBPF_WARN) {
		SPDLOG_WARN("{}", out);
	} else if (level == LIBBPF_INFO || level == LIBBPF_DEBUG) {
		SPDLOG_INFO("{}", out);
	}
	return ret;
}

bool emit_llvm_ir = false;

int empty_helper() noexcept
{
	std::fprintf(stderr, "Empty helper called\n");
	return 0;
}

static void register_all_empty_helpers(bpftime::bpftime_prog &prog)
{
	for (unsigned i = 0; i < 1000; i++) {
		prog.bpftime_prog_register_raw_helper(
			{ i, "empty_helper", empty_helper });
	}
}

// Read a whole file, returning false (after logging) on any open/read error.
static bool read_file_bytes(const std::filesystem::path &path,
			    const char *what, std::vector<uint8_t> &out)
{
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) {
		SPDLOG_ERROR("Unable to open {}", what);
		return false;
	}
	std::streamsize size = ifs.tellg();
	ifs.seekg(0, std::ios::beg);
	out.resize(size);
	if (!ifs.read((char *)out.data(), size)) {
		SPDLOG_ERROR("Unable to read {}", what);
		return false;
	}
	return true;
}

// Attach the standard helper groups, load the program and run the AOT compile.
// Returns an empty vector on failure; the caller turns that into exit code 1.
static std::vector<uint8_t> compile_aot(bpftime::bpftime_prog &prog,
					const char *name)
{
	register_all_empty_helpers(prog);
	prog.bpftime_prog_load(true);
	auto *vm = bpftime_llvm_instance(prog.get_vm());
	if (!vm) {
		SPDLOG_ERROR("Failed to create VM instance for {}", name);
		return {};
	}
	auto result = vm->do_aot_compile(emit_llvm_ir)
			      .value_or(std::vector<uint8_t>{});
	if (result.empty())
		SPDLOG_ERROR("Failed to AOT compile program {}", name);
	return result;
}

static bool write_aot_object(const std::filesystem::path &output,
			     const std::string &name,
			     const std::vector<uint8_t> &result)
{
	auto out_path = output / (name + ".o");
	std::ofstream ofs(out_path, std::ios::binary);
	ofs.write((const char *)result.data(), result.size());
	ofs.close();
	if (!ofs) {
		SPDLOG_ERROR("Failed to write {}", out_path.c_str());
		return false;
	}
	SPDLOG_INFO("Program {} written to {}", name, out_path.c_str());
	return true;
}

static int build_ebpf_program(const std::string &ebpf_elf,
			      const std::filesystem::path &output)
{
	bpf_object *obj = bpf_object__open(ebpf_elf.c_str());
	if (!obj) {
		SPDLOG_CRITICAL("Unable to open BPF elf: {}", errno);
		return 1;
	}
	std::unique_ptr<bpf_object, decltype(&bpf_object__close)> elf(
		obj, bpf_object__close);
	bpf_program *prog;
	bpf_object__for_each_program(prog, elf.get())
	{
		const char *name = bpf_program__name(prog);
		SPDLOG_INFO("Processing program {}", name);
		bpftime::bpftime_prog bpftime_prog(
			(const ebpf_inst *)bpf_program__insns(prog),
			bpf_program__insn_cnt(prog), name);
		auto result = compile_aot(bpftime_prog, name);
		if (result.empty() ||
		    !write_aot_object(output, name, result))
			return 1;
	}
	return 0;
}

static int compile_ebpf_program(const std::filesystem::path &output)
{
	using namespace bpftime;
	bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	const handler_manager *manager =
		shm_holder.global_shared_memory.get_manager();
	std::set<std::string> names;
	for (size_t i = 0; i < manager->size(); i++) {
		if (const auto *prog_ptr = std::get_if<bpf_prog_handler>(
			    &manager->get_handler(i))) {
			auto &prog = const_cast<bpf_prog_handler &>(*prog_ptr);
			auto new_prog = bpftime_prog(prog.insns.data(),
						     prog.insns.size(),
						     prog.name);
			auto result = compile_aot(new_prog, prog.name);
			if (result.empty())
				return 1;
			std::string name = prog.name;
			if (name.empty())
				name = "prog-" + std::to_string(i);
			while (!names.insert(name).second)
				name += "-" + std::to_string(i);
			if (!write_aot_object(output, name, result))
				return 1;
			// update the aot_insns in share memory
			prog.aot_insns.resize(result.size());
			std::copy(result.begin(), result.end(),
				  prog.aot_insns.begin());
		}
	}
	return 0;
}

static int load_ebpf_program(const std::filesystem::path &elf, int id)
{
	using namespace bpftime;
	std::vector<uint8_t> file_buf;
	if (!read_file_bytes(elf, "ELF file", file_buf))
		return 1;
	bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	const handler_manager *manager =
		shm_holder.global_shared_memory.get_manager();
	size_t handler_size = manager->size();
	if (id >= (int)handler_size || id < 0) {
		SPDLOG_ERROR("Invalid id {} not exist", id);
		return 1;
	}
	if (const auto *prog_ptr =
		    std::get_if<bpf_prog_handler>(&manager->get_handler(id))) {
		auto &prog = const_cast<bpf_prog_handler &>(*prog_ptr);
		// update the aot_insns in share memory
		prog.aot_insns.resize(file_buf.size());
		std::copy(file_buf.begin(), file_buf.end(),
			  prog.aot_insns.begin());
		return 0;
	}
	SPDLOG_ERROR("Invalid id {} not a bpf program", id);
	return 1;
}

static int run_ebpf_program(const std::filesystem::path &elf,
			    std::optional<std::string> memory)
{
	std::vector<uint8_t> file_buf;
	if (!read_file_bytes(elf, "ELF file", file_buf))
		return 1;
	std::vector<uint8_t> mem;
	if (memory.has_value() &&
	    !read_file_bytes(*memory, "memory file", mem))
		return 1;
	if (memory.has_value())
		SPDLOG_INFO("Memory size: {}", mem.size());

	bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_NO_CREATE);
	bpftime_set_runtime_config(bpftime::construct_runtime_config_from_env());
	const ebpf_inst insn[1] = {};
	bpftime::bpftime_prog bpftime_prog(insn, 0, "bpf_main");
	bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
		.add_helper_group_to_prog(&bpftime_prog);
	bpftime::bpftime_helper_group::get_shm_maps_helper_group()
		.add_helper_group_to_prog(&bpftime_prog);
	if (bpftime_prog.load_aot_object(file_buf) < 0)
		return 1;
	uint64_t retval;
	int ret = bpftime_prog.bpftime_prog_exec(mem.data(), mem.size(), &retval);
	if (ret < 0) {
		SPDLOG_ERROR("Failed to exec the eBPF program: {}", ret);
		return 1;
	}
	// The program's return value is this command's result, not a diagnostic:
	// it stays on stdout like `bpftimetool`'s result lines, so `run` keeps a
	// stable machine-readable contract when logs are redirected.
	std::cout << "Output: " << retval << std::endl;
	return 0;
}

// Shared -o/--output and -e/--emit_llvm options for the build/compile commands.
static void add_output_and_emit_args(argparse::ArgumentParser &command)
{
	command.add_argument("-o", "--output")
		.default_value(".")
		.help("Output directory (There might be multiple output files for a single input)");
	command.add_argument("-e", "--emit_llvm")
		.default_value(false)
		.implicit_value(true)
		.help("Emit LLVM IR for the eBPF program");
}

int main(int argc, const char **argv)
{
	// Resolve the log destination before anything else logs: until this
	// runs, SPDLOG_* goes to spdlog's default logger, which writes to
	// stdout regardless of BPFTIME_LOG_OUTPUT.
	const char *logger_target = getenv("BPFTIME_LOG_OUTPUT");
	bpftime::bpftime_set_logger(logger_target == nullptr ?
					    DEFAULT_LOGGER_OUTPUT_PATH :
					    logger_target);
	spdlog::cfg::load_env_levels();
	libbpf_set_print(_libbpf_print);
	argparse::ArgumentParser program(argv[0]);

	argparse::ArgumentParser build_command("build");
	build_command.add_description(
		"Build native ELF(s) from eBPF ELF Object."
		"Each program in the eBPF ELF object will be built into a single native ELF");
	build_command.add_argument("EBPF_ELF")
		.help("Path to an eBPF ELF executable");
	add_output_and_emit_args(build_command);

	argparse::ArgumentParser run_command("run");
	run_command.add_description("Run an native eBPF program");
	run_command.add_argument("PATH").help("Path to the ELF file");
	run_command.add_argument("MEMORY")
		.help("Path to the memory file")
		.nargs(0, 1);

	argparse::ArgumentParser compile_command("compile");
	compile_command.add_description(
		"Compile the eBPF program loaded in shared memory");
	add_output_and_emit_args(compile_command);

	argparse::ArgumentParser load_command("load");
	load_command.add_description(
		"Load an eBPF AOTed ELF file into shared memory");
	load_command.add_argument("PATH").help("Path to the ELF file");
	load_command.add_argument("ID")
		.help("ID of the program to load")
		.scan<'d', int>();

	program.add_subparser(load_command);
	program.add_subparser(build_command);
	program.add_subparser(run_command);
	program.add_subparser(compile_command);

	try {
		program.parse_args(argc, argv);
	} catch (const std::exception &err) {
		std::cerr << err.what() << std::endl;
		std::cerr << program;
		std::exit(1);
	}
	if (!program) {
		std::cerr << program;
		std::exit(1);
	}
	if (program.is_subcommand_used(build_command)) {
		emit_llvm_ir = build_command.get<bool>("emit_llvm");
		return build_ebpf_program(
			build_command.get<std::string>("EBPF_ELF"),
			build_command.get<std::string>("output"));
	} else if (program.is_subcommand_used(run_command)) {
		auto memory = run_command.is_used("MEMORY") ?
				      std::make_optional(run_command.get<std::string>("MEMORY")) :
				      std::nullopt;
		return run_ebpf_program(run_command.get<std::string>("PATH"),
					std::move(memory));
	} else if (program.is_subcommand_used(compile_command)) {
		emit_llvm_ir = compile_command.get<bool>("emit_llvm");
		return compile_ebpf_program(
			compile_command.get<std::string>("output"));
	} else if (program.is_subcommand_used(load_command)) {
		return load_ebpf_program(load_command.get<std::string>("PATH"),
					 load_command.get<int>("ID"));
	}
	return 0;
}
