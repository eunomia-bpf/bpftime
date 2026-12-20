// SPDX-License-Identifier: MIT
// macOS DYLD_INSERT_LIBRARIES preload test: spawn the victim suspended, attach
// an array-map uprobe in shared memory, resume it and verify the 100 hits.
#include "ebpf_inst.h"
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include <crt_externs.h>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
using namespace bpftime;
extern "C" uint64_t bpftime_macos_demo_compute(uint64_t, uint64_t);
static constexpr uint32_t kCalls = 100;
// Reaps a stranded child and removes the private segment; destroying the
// segment also releases the map/prog/event/link handlers it owns.
struct cleanup_guard {
	pid_t child = -1;
	~cleanup_guard()
	{
		if (child > 0) {
			kill(child, SIGKILL);
			int st;
			waitpid(child, &st, 0);
		}
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
	}
};
static int fail(const std::string &m)
{ std::cerr << "PRELOAD-TEST-FAIL: " << m << "\n"; return 1; }
int main(int argc, char **argv)
{
	if (argc != 3)
		return fail("usage: macos_preload_driver <agent.dylib> <victim>");
	cleanup_guard guard;
	const std::string shm = "bpftime-preload-test-" + std::to_string(getpid());
	if (setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1) ||
	    setenv("DYLD_INSERT_LIBRARIES", argv[1], 1))
		return fail("setenv failed");
	bpftime_remove_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
	runtime_config config{};
	config.jit_enabled = false;
	config.enable_kernel_helper_group = false;
	bpftime_set_runtime_config(std::move(config));
	bpf_map_attr attr{ .type = static_cast<uint32_t>(
				  bpf_map_type::BPF_MAP_TYPE_ARRAY),
			   .key_size = sizeof(uint32_t),
			   .value_size = sizeof(uint64_t), .max_ents = 1 };
	const int map_fd = bpftime_maps_create(-1, "preload_counter", attr);
	if (map_fd < 0) return fail("map creation failed");
	const uint32_t key = 0;
	const ebpf_inst insns[] = {
		{ EBPF_OP_STW, 10, 0, -4, 0 },
		{ EBPF_OP_LDDW, 1, 1, 0, map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_CALL, 0, 0, 0, 1 },
		{ EBPF_OP_JEQ_IMM, 0, 0, 3, 0 },
		{ EBPF_OP_LDXDW, 1, 0, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 1, 0, 0, 1 },
		{ EBPF_OP_STXDW, 0, 1, 0, 0 },
		{ EBPF_OP_MOV64_IMM, 0, 0, 0, 0 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	const int prog_fd = bpftime_progs_create(
		-1, insns, std::size(insns), "preload_on_entry",
		static_cast<int>(bpf_prog_type::BPF_PROG_TYPE_KPROBE));
	if (prog_fd < 0) return fail("prog creation failed");
	// Resolve the linked target with dladdr, as example/macos/main.cpp does.
	Dl_info info{};
	if (dladdr(reinterpret_cast<const void *>(&bpftime_macos_demo_compute),
		   &info) == 0 || !info.dli_fname || !info.dli_fbase)
		return fail("dladdr failed for target symbol");
	const uint64_t off = reinterpret_cast<uintptr_t>(
				     &bpftime_macos_demo_compute) -
			     reinterpret_cast<uintptr_t>(info.dli_fbase);
	posix_spawnattr_t sa;
	posix_spawnattr_init(&sa);
	posix_spawnattr_setflags(&sa, POSIX_SPAWN_START_SUSPENDED);
	const std::string calls = std::to_string(kCalls);
	char *const child_argv[] = { argv[2], const_cast<char *>(calls.c_str()),
				     nullptr };
	if (posix_spawn(&guard.child, argv[2], nullptr, &sa, child_argv,
			*_NSGetEnviron()))
		return fail("posix_spawn failed");
	posix_spawnattr_destroy(&sa);
	const int event_fd = bpftime_uprobe_create(
		-1, static_cast<int>(guard.child), info.dli_fname, off, false, 0);
	if (event_fd < 0) return fail("uprobe create failed");
	bpf_link_create_args la{};
	la.prog_fd = prog_fd;
	la.target_fd = event_fd;
	la.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	const int link_fd = bpftime_link_create(-1, &la);
	if (link_fd < 0) return fail("link create failed");
	if (kill(guard.child, SIGCONT)) return fail("SIGCONT failed");
	int status = 0;
	if (waitpid(guard.child, &status, 0) < 0) return fail("waitpid failed");
	guard.child = -1; // reaped; never kill a recycled pid
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
		return fail("victim did not exit cleanly");
	const auto *obs = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &key));
	if (!obs || *obs != kCalls) return fail("uprobe call count mismatch");
	std::cout << "PRELOAD-TEST-PASS observed=" << *obs << "\n";
	return 0;
}
