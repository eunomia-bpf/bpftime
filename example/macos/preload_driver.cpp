// SPDX-License-Identifier: MIT
// Spawns macos_preload_victim suspended under DYLD_INSERT_LIBRARIES=agent,
// installs an array-map uprobe in SHM, resumes it and verifies the count.
#include "ebpf_inst.h"
#include "bpftime_shm.hpp"

#include <cerrno>
#include <cstdint>
#include <crt_externs.h>
#include <dlfcn.h>
#include <iostream>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace bpftime;

static int fail(const std::string &msg)
{
	std::cerr << "PRELOAD-TEST-FAIL: " << msg << "\n";
	return 1;
}

// Local (not global): releases fds, reaps a stranded child and removes the
// private SHM segment while the runtime globals are still alive.
struct cleanup_guard {
	int map_fd = -1, prog_fd = -1, event_fd = -1, link_fd = -1;
	pid_t child = -1;
	~cleanup_guard()
	{
		for (int fd : { link_fd, event_fd, prog_fd, map_fd })
			if (fd >= 0) {
				bpftime_close(fd);
				::close(fd);
			}
		if (child > 0) { // still tracked: never signal a reaped pid
			(void)kill(child, SIGKILL);
			int status = 0;
			while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
		}
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
	}
};

int main(int argc, char **argv)
{
	if (argc != 5)
		return fail("usage: <agent.dylib> <victim> <target.dylib> <iters>");
	const char *victim_exe = argv[2];
	const char *target_dylib = argv[3];
	const uint32_t iters = static_cast<uint32_t>(std::stoul(argv[4]));
	cleanup_guard guard;

	try {
		// The suspended child inherits this environment, so setenv()
		// alone passes it the private SHM name and dyld insertion.
		const std::string shm_name =
			"bpftime-preload-test-" + std::to_string(getpid());
		if (setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) != 0 ||
		    setenv("DYLD_INSERT_LIBRARIES", argv[1], 1) != 0)
			return fail("setenv failed");

		bpftime_remove_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
		runtime_config config{};
		config.set_vm_name("ubpf");
		config.jit_enabled = false;
		config.enable_kernel_helper_group = false;
		config.enable_ufunc_helper_group = false;
		config.enable_shm_maps_helper_group = true;
		bpftime_set_runtime_config(runtime_config(config));

		bpf_map_attr attr{};
		attr.type = static_cast<uint32_t>(bpf_map_type::BPF_MAP_TYPE_ARRAY);
		attr.key_size = sizeof(uint32_t);
		attr.value_size = sizeof(uint64_t);
		attr.max_ents = 1;
		guard.map_fd = bpftime_maps_create(-1, "preload_counter", attr);
		if (guard.map_fd < 0) return fail("map creation failed");
		// The fresh array map value-initializes to zero; slot 0 counts hits.
		const uint32_t key = 0;
		const ebpf_inst insns[] = {
			{ EBPF_OP_STW, 10, 0, -4, 0 },
			{ EBPF_OP_LDDW, 1, 1, 0, guard.map_fd }, { 0, 0, 0, 0, 0 },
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
		guard.prog_fd = bpftime_progs_create(
			-1, insns, std::size(insns), "preload_on_entry",
			static_cast<int>(bpf_prog_type::BPF_PROG_TYPE_KPROBE));
		if (guard.prog_fd < 0) return fail("prog creation failed");

		void *handle = dlopen(target_dylib, RTLD_NOW | RTLD_LOCAL);
		void *sym = handle ? dlsym(handle, "bpftime_macos_demo_compute")
				   : nullptr;
		Dl_info info{};
		if (!sym || dladdr(sym, &info) == 0 || !info.dli_fbase)
			return fail(std::string("resolve target: ") + dlerror());
		const uint64_t offset = reinterpret_cast<uintptr_t>(sym) -
				       reinterpret_cast<uintptr_t>(info.dli_fbase);

		posix_spawnattr_t spawn_attr;
		posix_spawnattr_init(&spawn_attr);
		posix_spawnattr_setflags(&spawn_attr, POSIX_SPAWN_START_SUSPENDED);
		const std::string iters_str = std::to_string(iters);
		char *const child_argv[] = { const_cast<char *>(victim_exe),
					     const_cast<char *>(iters_str.c_str()),
					     nullptr };
		if (posix_spawn(&guard.child, victim_exe, nullptr, &spawn_attr,
				child_argv, *_NSGetEnviron()) != 0)
			return fail("posix_spawn failed");
		posix_spawnattr_destroy(&spawn_attr);

		guard.event_fd = bpftime_uprobe_create(
			-1, static_cast<int>(guard.child), target_dylib, offset,
			false, 0);
		if (guard.event_fd < 0) return fail("uprobe create failed");
		bpf_link_create_args link_args{};
		link_args.prog_fd = guard.prog_fd;
		link_args.target_fd = guard.event_fd;
		link_args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
		guard.link_fd = bpftime_link_create(-1, &link_args);
		if (guard.link_fd < 0) return fail("link create failed");

		if (kill(guard.child, SIGCONT) != 0) return fail("SIGCONT failed");
		int status = 0;
		if (waitpid(guard.child, &status, 0) < 0) return fail("waitpid failed");
		guard.child = -1; // reaped; the guard must not kill a recycled pid
		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
			return fail("victim did not exit cleanly");

		const auto *observed = static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(guard.map_fd, &key));
		if (!observed || *observed != iters)
			return fail("uprobe call count mismatch");
		std::cout << "PRELOAD-TEST-PASS observed=" << *observed << "\n";
		return 0;
	} catch (const std::exception &ex) {
		return fail(std::string("exception: ") + ex.what());
	}
}
