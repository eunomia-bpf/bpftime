#include "../../probe.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

using clock_type = std::chrono::high_resolution_clock;

struct bench_options {
	uint64_t iters = 20000;
	uint64_t max_entries = 1024;
	uint64_t value_size = 8;
	uint64_t thread_count = PER_THREAD ? 1024 : 1;
	bool enable_gdrcopy = false;
	uint64_t gdrcopy_max_per_key_bytes = 4096;
};

static bench_options parse_args(int argc, char **argv)
{
	bench_options opt;
	for (int i = 1; i < argc; ++i) {
		std::string_view arg = argv[i];
		auto read = [&](std::string_view name, uint64_t &out) {
			if (arg == name && i + 1 < argc) {
				out = std::strtoull(argv[++i], nullptr, 10);
				return true;
			}
			if (!arg.starts_with(name) ||
			    arg.size() <= name.size() + 1 ||
			    arg[name.size()] != '=')
				return false;
			char *end;
			auto value = std::strtoull(argv[i] + name.size() + 1,
						   &end, 10);
			if (*end)
				return false;
			out = value;
			return true;
		};
		if (read("--iters", opt.iters) ||
		    read("--max-entries", opt.max_entries) ||
		    read("--value-size", opt.value_size) ||
		    (PER_THREAD && read("--thread-count", opt.thread_count)) ||
		    read("--gdrcopy-max-per-key-bytes",
			 opt.gdrcopy_max_per_key_bytes))
			continue;
		if (arg == "--gdrcopy" && i + 1 < argc) {
			opt.enable_gdrcopy =
				std::strtoull(argv[++i], nullptr, 10) != 0;
			continue;
		}
		std::cerr << "Unknown argument: " << argv[i] << "\n";
		std::exit(1);
	}
	return opt;
}

static uint32_t lcg_next(uint32_t &state, uint32_t modulus)
{
	state = state * 1664525u + 1013904223u;
	if (modulus == 0) {
		return state;
	}
	return state % modulus;
}

static void print_result(const char *label, uint64_t iters,
			 std::chrono::nanoseconds duration)
{
	double ns_per_op =
		static_cast<double>(duration.count()) / (double)iters;
	double ops_per_sec = 1e9 / ns_per_op;
	std::cout.setf(std::ios::fixed);
	std::cout.precision(1);
	std::cout << label << ": " << ns_per_op << " ns/op"
		  << " (" << ops_per_sec << " ops/s)\n";
}

int main(int argc, char **argv)
{
	bool loaded = argc > 1 && !std::strcmp(argv[1], "--");
	auto opt = parse_args(argc - loaded, argv + loaded);
	if (!opt.max_entries || opt.max_entries > UINT32_MAX ||
	    !opt.thread_count || !opt.value_size || opt.value_size > UINT32_MAX ||
	    opt.thread_count > SIZE_MAX / opt.value_size)
		return 1;

	// Configure the CUDA backend before it sees the first BPF syscall.
	if (!loaded) {
		auto set = [](const char *key, uint64_t value) {
			return setenv(key, std::to_string(value).c_str(), 1);
		};
		if (set("BPFTIME_MAP_GPU_THREAD_COUNT", opt.thread_count) ||
		    set("BPFTIME_GPU_ARRAY_GDRCOPY", opt.enable_gdrcopy) ||
		    set("BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES",
			opt.gdrcopy_max_per_key_bytes))
			return 1;
		std::vector<const char *> cmd{ BPFTIME, "-i",	 LIBDIR,
					       "load",	argv[0], "--" };
		cmd.insert(cmd.end(), argv + 1, argv + argc + 1);
		return !run_bpftime(cmd.data(),
				    !std::getenv("BPFTIME_GLOBAL_SHM_NAME"));
	}

	// GPU map IDs are outside the range of Linux's enum bpf_map_type.
	union bpf_attr attr{};
	attr.map_type = PER_THREAD ? 1502 : 1503;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = opt.value_size;
	attr.max_entries = opt.max_entries;
	int map_fd = syscall(SYS_bpf, BPF_MAP_CREATE, &attr, sizeof(attr));
	if (map_fd < 0) {
		std::perror("BPF_MAP_CREATE");
		return 1;
	}

	std::vector<uint8_t> value(opt.value_size * opt.thread_count, 0);

	// Pre-fill the map with some values to avoid ENOENT on lookups.
	for (uint32_t i = 0; i < opt.max_entries; ++i) {
		uint32_t key = i;
		if (bpf_map_update_elem(map_fd, &key, value.data(), 0)) {
			std::perror("bpf_map_update_elem (prefill)");
			return 1;
		}
	}

	// Update benchmark.
	uint32_t state = 0x12345678u;
	auto start_update = clock_type::now();
	for (uint64_t i = 0; i < opt.iters; ++i) {
		uint32_t key =
			lcg_next(state, (uint32_t)opt.max_entries);
		if (bpf_map_update_elem(map_fd, &key, value.data(), 0)) {
			std::perror("bpf_map_update_elem");
			return 1;
		}
	}
	auto end_update = clock_type::now();

	// Lookup benchmark.
	state = 0xdeadbeefu;
	auto start_lookup = clock_type::now();
	for (uint64_t i = 0; i < opt.iters; ++i) {
		uint32_t key =
			lcg_next(state, (uint32_t)opt.max_entries);
		if (bpf_map_lookup_elem(map_fd, &key, value.data())) {
			std::perror("bpf_map_lookup_elem");
			return 1;
		}
	}
	auto end_lookup = clock_type::now();

	auto update_ns =
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			end_update - start_update);
	auto lookup_ns =
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			end_lookup - start_lookup);

	std::cout << "iters=" << opt.iters
		  << " max_entries=" << opt.max_entries
		  << " value_size=" << opt.value_size << " bytes"
		  << " thread_count=" << opt.thread_count
		  << " gdrcopy=" << (opt.enable_gdrcopy ? 1 : 0)
		  << " gdrcopy_max_per_key_bytes="
		  << opt.gdrcopy_max_per_key_bytes << "\n";
	print_result("update", opt.iters, update_ns);
	print_result("lookup", opt.iters, lookup_ns);

	close(map_fd);
	return 0;
}
