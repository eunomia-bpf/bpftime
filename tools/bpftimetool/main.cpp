#include "arguments.hpp"
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <signal.h>
#include <string>
#include <variant>
#include <vector>
#include <spdlog/spdlog.h>
#include <spdlog/cfg/env.h>
#include <bpftime_logger.hpp>
#include <bpftime_shm.hpp>
#include <bpftime_shm_internal.hpp>
#include <boost/interprocess/exceptions.hpp>
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpf_attach_ctx.hpp"
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include <nv_attach_impl.hpp>
#include <nv_attach_private_data.hpp>
#endif
#include <new>
using namespace std;
using namespace bpftime;

#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
// Plain function-pointer factory required by register_attach_impl.
static attach::attach_private_data *
make_nv_attach_private_data(const std::string_view &sv, int &err)
{
	auto *priv_data = new (std::nothrow) attach::nv_attach_private_data();
	if (priv_data == nullptr) {
		err = -ENOMEM;
		return nullptr;
	}
	if (int e = priv_data->initialize_from_string(sv); e < 0) {
		err = e;
		delete priv_data;
		return nullptr;
	}
	err = 0;
	return priv_data;
}
#endif

static bool open_existing_global_shm(const char *export_argv0 = nullptr)
{
	try {
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		return true;
	} catch (const boost::interprocess::interprocess_exception &e) {
		const std::string shm_path =
			std::string("/dev/shm/") + bpftime::get_global_shm_name();
		cerr << "Error: Failed to access shared memory: " << e.what()
		     << endl
		     << "Hint: Shared memory may not exist, be corrupted, or permission denied."
		     << endl
		     << "Current shared memory: " << shm_path << endl;
		if (std::string(e.what()).find("Permission denied") !=
		    std::string::npos) {
			cerr << "Try running with sudo or check if the shared memory was created by root."
			     << endl;
		} else if (export_argv0) {
			cerr << "Try:" << endl
			     << "  1. Remove corrupted shared memory: rm -f "
			     << shm_path << endl
			     << "  2. Restart bpftime server: bpftime load <your_ebpf_program>"
			     << endl
			     << "  3. Or use: " << export_argv0 << " remove"
			     << endl;
		} else {
			cerr << "Hint: Shared memory does not exist. Please ensure bpftime server is running."
			     << endl;
		}
		return false;
	}
}

// Load the whole input file, keeping the original per-step diagnostics.
static bool read_input_file(const std::string &path,
			    std::vector<uint8_t> &data)
{
	std::error_code ec;
	if (std::filesystem::is_directory(path, ec)) {
		cerr << "Data in file is a directory" << endl;
		return false;
	}
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) {
		cerr << "Unable to open data in file" << endl;
		return false;
	}
	std::streamsize size = ifs.tellg();
	if (size < 0) {
		cerr << "Unable to determine size of data in file" << endl;
		return false;
	}
	ifs.seekg(0, std::ios::beg);
	data.resize(size);
	if (size > 0 && !ifs.read((char *)data.data(), size)) {
		cerr << "Unable to read data in file" << endl;
		return false;
	}
	return true;
}

int bpftime_run_ebpf_program(int id, const std::string &data_in_file,
			     int repeat_N, const std::string &run_type)
{
	cout << "Running eBPF program with id " << id << " and data in file "
	     << data_in_file << endl;
	cout << "Repeat N: " << repeat_N << " with run type " << run_type
	     << endl;
	std::vector<uint8_t> data_in;
	if (!read_input_file(data_in_file, data_in)) {
		return 1;
	}
	if (!open_existing_global_shm()) {
		return 1;
	}
	const handler_manager *manager =
		shm_holder.global_shared_memory.get_manager();
	if (manager == nullptr) {
		cerr << "Unable to access shared memory manager" << endl;
		return 1;
	}
	size_t handler_size = manager->size();
	if ((size_t)id >= handler_size || id < 0) {
		cerr << "Invalid id " << id << " not exist" << endl;
		return 1;
	}
	if (const auto *prog =
		    std::get_if<bpf_prog_handler>(&manager->get_handler(id))) {
		auto new_prog = bpftime_prog(prog->insns.data(),
					     prog->insns.size(),
					     prog->name.c_str());
		bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(&new_prog);
		bpftime::bpftime_helper_group::get_shm_maps_helper_group()
			.add_helper_group_to_prog(&new_prog);
		int load_result = 0;
		if (run_type == "JIT") {
			load_result = new_prog.bpftime_prog_load(true);
		} else if (run_type == "AOT") {
			if (prog->aot_insns.size() == 0) {
				cerr << "AOT instructions not found" << endl;
				return 1;
			}
			load_result = new_prog.load_aot_object(
				prog->aot_insns.data(),
				prog->aot_insns.size());
		} else if (run_type == "INTERPRET") {
			load_result = new_prog.bpftime_prog_load(false);
		} else {
			cerr << "Unknown run type " << run_type << endl;
			return 1;
		}
		if (load_result < 0) {
			cerr << "Failed to load eBPF program in " << run_type
			     << " mode" << endl;
			return 1;
		}
		if (repeat_N <= 0) {
			std::cerr << "Invalid repeat count " << repeat_N << std::endl;
			return 1;
		}
		uint64_t return_val = 0;
		auto start = std::chrono::steady_clock::now();
		for (int i = 0; i < repeat_N; i++) {
			if (new_prog.bpftime_prog_exec(data_in.data(), data_in.size(),
						       &return_val) < 0) {
				std::cerr << "Failed to execute eBPF program" << std::endl;
				return 1;
			}
		}
		auto time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				       std::chrono::steady_clock::now() - start)
				       .count() /
			       repeat_N;
		std::cout << "Time taken: " << time_ns << " ns" << std::endl;
		std::cout << "Return value: " << return_val << std::endl;
		return 0;
	}
	cerr << "Invalid id " << id << " not a bpf program" << endl;
	return 1;
}

// Program ids are the loader's file descriptors, so a program is removed only
// after every loader has exited. Closing it also removes its links and the
// perf events they attach to (handler_manager::clear_id_at); maps stay.
static int remove_program(int id)
{
	if (!open_existing_global_shm()) {
		return 1;
	}
	bool loader_alive = false;
	shm_holder.global_shared_memory
		.iterate_all_pids_in_alive_syscall_server_set(
			[](int pid, void *raw) {
				if (kill(pid, 0) == 0 || errno == EPERM)
					*static_cast<bool *>(raw) = true;
			},
			&loader_alive);
	if (loader_alive) {
		cerr << "Error: a bpftime loader is still running; program ids are its file descriptors, so stop it first"
		     << endl;
		return 1;
	}
	if (!bpftime_is_prog_fd(id)) {
		cerr << "Error: " << id
		     << " is not a program id; list ids with bpftimetool export"
		     << endl;
		return 1;
	}
	bpftime_close(id);
	return 0;
}

// Main program
int main(int argc, char *argv[])
{
	// Resolve the log destination before anything else logs: until this
	// runs, SPDLOG_* goes to spdlog's default logger, which writes to
	// stdout regardless of BPFTIME_LOG_OUTPUT.
	const char *logger_target = getenv("BPFTIME_LOG_OUTPUT");
	bpftime::bpftime_set_logger(logger_target == nullptr ?
					    DEFAULT_LOGGER_OUTPUT_PATH :
					    logger_target);
	spdlog::cfg::load_env_levels();
#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
	tool_arguments args(argv[0], true);
#else
	tool_arguments args(argv[0]);
#endif
	std::string parse_err;
	if (!args.parse(argc, argv, parse_err)) {
		cerr << "Error: " << parse_err << endl << args.program;
		return 1;
	}
	if (args.program.is_subcommand_used(args.load)) {
		bpftime_initialize_global_shm(
			shm_open_type::SHM_CREATE_OR_OPEN);
		int fd = args.load.get<int>("fd");
		auto json_str = args.load.get<std::string>("JSON");
		return bpftime_import_shm_handler_from_json(fd,
							    json_str.c_str());
	} else if (args.program.is_subcommand_used(args.export_cmd)) {
		auto filename = args.export_cmd.get<std::string>("filename");

		// Check if output file is the current shared memory device
		std::string shm_name = bpftime::get_global_shm_name();
		std::string shm_path = "/dev/shm/" + shm_name;
		if (filename == shm_path) {
			cerr << "Error: Output file cannot be the shared memory device file." << endl
			     << "Hint: export outputs to JSON file, not to shared memory itself." << endl
			     << "Current shared memory: " << shm_path << endl
			     << "Example: " << argv[0] << " export /tmp/output.json" << endl;
			return 1;
		}

		if (!open_existing_global_shm(argv[0])) {
			return 1;
		}
		return bpftime_export_global_shm_to_json(filename.c_str());
	} else if (args.program.is_subcommand_used(args.import_cmd)) {
		bpftime_initialize_global_shm(
			shm_open_type::SHM_CREATE_OR_OPEN);
		// Opening an existing segment must not replace its runtime config.
		auto filename = args.import_cmd.get<std::string>("filename");
		return bpftime_import_global_shm_from_json(filename.c_str());
	} else if (args.program.is_subcommand_used(args.remove)) {
		if (auto id = args.remove.present<int>("--prog")) {
			return remove_program(*id);
		}
		bpftime_remove_global_shm();
		return 0;
	} else if (args.program.is_subcommand_used(args.run)) {
		return bpftime_run_ebpf_program(
			args.run.get<int>("id"), args.run.get<std::string>("data_file"),
			args.run.present<int>("--repeat").value_or(1),
			args.run.present<std::string>("--type").value_or("JIT"));
	}
#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
	else if (args.program.is_subcommand_used(args.cuda)) {
		auto program_name = args.cuda.get<std::string>("program");
		int run_count = args.cuda.present<int>("count").value_or(1);
		auto dims = args.cuda.get<std::vector<int>>("dimensions");
		if (!open_existing_global_shm()) {
			return 1;
		}
		auto &runtime_config = bpftime_get_runtime_config();
		bpftime_set_logger(
			std::string(runtime_config.get_logger_output_path()));
		bpf_attach_ctx ctx;
		static const int cuda_attach_types[] = {
			bpftime::attach::ATTACH_CUDA_PROBE,
			bpftime::attach::ATTACH_CUDA_RETPROBE
		};
		ctx.register_attach_impl(cuda_attach_types, 2,
					 std::make_unique<attach::nv_attach_impl>(),
					 make_nv_attach_private_data);
		ctx.init_attach_ctx_from_handlers(runtime_config);
		if (auto impl = ctx.find_nv_attach_impl(); impl) {
			const int id = (*impl)->find_attach_entry_by_program_name(
				program_name.c_str());
			if (id == -1) {
				SPDLOG_ERROR("Unable to find program: {}",
					     program_name.c_str());
				return 1;
			}
			int err = 0;
			if (!dims.empty()) {
				err = (*impl)->run_attach_entry_on_gpu(
					id, run_count, dims[0], dims[1], dims[2],
					dims[3], dims[4], dims[5]);
			} else {
				err = (*impl)->run_attach_entry_on_gpu(
					id, run_count);
			}
			if (err) {
				SPDLOG_ERROR("Unable to run program: {}", err);
				return 1;
			}
			return 0;
		}
		SPDLOG_ERROR("nv_attach_impl not found!");
		return 1;
	}
#endif
	return EXIT_SUCCESS;
}
