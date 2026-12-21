/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include <catch2/catch_test_macros.hpp>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__)) && \
	BPFTIME_HAVE_FRIDA_ATTACH
#include "../bpftime_agent_ipc.h"
#include "shm_allocation_test_paths.hpp"
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpf_attach_ctx.hpp"
#include "uprobe_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include <linux/bpf.h>
#include <linux/filter.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <utility>

namespace
{

constexpr int MAP_A_FD = 1200;
constexpr int PROG_A_FD = 1201;
constexpr int MAP_B_FD = 1202;
constexpr int PROG_B_FD = 1203;

struct shm_fixture {
	std::string name;
	shm_fixture()
	{
		name = "bpftime-agent-dlopen-test-" + std::to_string(getpid());
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		create();
	}
	void create()
	{
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime::bpftime_set_runtime_config(
			std::move(config));
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};

struct dso_symbol {
	std::string path;
	uint64_t offset = 0;
};

dso_symbol dso_symbol_offset(const char *lib_path, const char *symbol)
{
	void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
	REQUIRE(handle != nullptr);
	void *sym = dlsym(handle, symbol);
	REQUIRE(sym != nullptr);
	const char *slash = strrchr(lib_path, '/');
	std::string base_name = slash ? slash + 1 : lib_path;
	uint64_t lowest = UINT64_MAX;
	std::string mapped_path;
	std::ifstream maps("/proc/self/maps");
	std::string line;
	while (std::getline(maps, line)) {
		if (line.find(base_name) == std::string::npos)
			continue;
		uint64_t start = 0;
		char path_buf[4096] = {};
		if (sscanf(line.c_str(), "%lx-%*x %*4s %*x %*s %*u %4095s",
			   &start, path_buf) >= 1 &&
		    start < lowest) {
			lowest = start;
			if (path_buf[0] == '/')
				mapped_path = path_buf;
		}
	}
	REQUIRE(lowest != UINT64_MAX);
	REQUIRE(!mapped_path.empty());
	uint64_t offset = reinterpret_cast<uint64_t>(sym) - lowest;
	REQUIRE(dlclose(handle) == 0);
	return { std::move(mapped_path), offset };
}

int create_hit_prog(int prog_fd, int map_fd, const char *name,
		    bpf_prog_type type = BPF_PROG_TYPE_KPROBE)
{
	bpf_insn prog[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, BPF_PSEUDO_MAP_FD, 0, 0,
				      map_fd, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_ST_MEM(BPF_W, BPF_REG_2, 0, 0),
		BPF_EMIT_CALL(BPF_FUNC_map_lookup_elem),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 3),
		BPF_LDX_MEM(BPF_DW, BPF_REG_1, BPF_REG_0, 0),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_1, 1),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_1, 0),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	return bpftime_progs_create(
		prog_fd, reinterpret_cast<const ebpf_inst *>(prog),
		sizeof(prog) / sizeof(prog[0]), name, type);
}

int create_array_map(int fd, const char *name)
{
	return bpftime_maps_create(
		fd, name,
		bpftime::bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
				       .key_size = sizeof(uint32_t),
				       .value_size = sizeof(uint64_t),
				       .max_ents = 1 });
}

void create_uprobe_link(int prog_fd, const char *lib_path, uint64_t offset)
{
	int perf_fd =
		bpftime_uprobe_create(-1, -1, lib_path, offset, false, 0);
	REQUIRE(perf_fd >= 0);
	bpf_link_create_args args{};
	args.prog_fd = prog_fd;
	args.target_fd = static_cast<uint32_t>(perf_fd);
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	REQUIRE(bpftime_link_create(-1, &args) >= 0);
}

// Creates the array map, hit program and uprobe link of one dlopen probe.
void attach_dlopen_probe(int map_fd, int prog_fd, const char *map_name,
			 const char *prog_name, const dso_symbol &sym)
{
	REQUIRE(create_array_map(map_fd, map_name) >= 0);
	REQUIRE(create_hit_prog(prog_fd, map_fd, prog_name) >= 0);
	create_uprobe_link(prog_fd, sym.path.c_str(), sym.offset);
}

uint64_t read_map_value(int fd)
{
	uint32_t key = 0;
	const void *value = bpftime_map_lookup_elem(fd, &key);
	return value == nullptr ? 0 : *static_cast<const uint64_t *>(value);
}

std::string read_line(int fd)
{
	std::string result;
	char ch = 0;
	for (;;) {
		pollfd pfd{ fd, POLLIN, 0 };
		REQUIRE(poll(&pfd, 1, 10000) == 1);
		if (read(fd, &ch, 1) != 1 || ch == '\n')
			break;
		result.push_back(ch);
	}
	return result;
}

// Spawns bpftime-agent-dlopen-helper under the preloaded agent and owns the
// control pipe, output pipe, and child lifetime.
struct dlopen_child {
	pid_t pid = -1;
	int input = -1;
	int output = -1;

	dlopen_child(const char *lib_path, bool clear_ld_library_path = false,
		     const char *preload = BPFTIME_AGENT_LIBRARY,
		     bool skip = false, bool ipc = false)
	{
		int ctrl_pipe[2], out_pipe[2];
		REQUIRE(pipe(ctrl_pipe) == 0);
		REQUIRE(pipe(out_pipe) == 0);
		pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			close(ctrl_pipe[1]);
			close(out_pipe[0]);
			dup2(out_pipe[1], STDOUT_FILENO);
			close(out_pipe[1]);
			setenv("LD_PRELOAD", preload, 1);
			unsetenv("BPFTIME_USED");
			if (clear_ld_library_path)
				unsetenv("LD_LIBRARY_PATH");
			if (ipc)
				setenv("BPFTIME_ENABLE_AGENT_IPC", "1", 1);
			else
				unsetenv("BPFTIME_ENABLE_AGENT_IPC");
			if (skip)
				setenv("BPFTIME_AGENT_DENY_PROCESS",
				       "bpftime-agent-dlopen-helper", 1);
			else
				unsetenv("BPFTIME_AGENT_DENY_PROCESS");
			unsetenv("BPFTIME_AGENT_ALLOW_PROCESS");
			std::string fd_arg = std::to_string(ctrl_pipe[0]);
			execl(BPFTIME_AGENT_DLOPEN_HELPER,
			      "bpftime-agent-dlopen-helper", lib_path,
			      fd_arg.c_str(), nullptr);
			_exit(127);
		}
		close(ctrl_pipe[0]);
		close(out_pipe[1]);
		input = ctrl_pipe[1];
		output = out_pipe[0];
	}

	void command(char cmd, const char *expected = "done")
	{
		REQUIRE(write(input, &cmd, 1) == 1);
		REQUIRE(read_line(output) == expected);
	}

	int wait_exit()
	{
		REQUIRE(write(input, "q", 1) == 1);
		int status = 0;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		pid = -1;
		REQUIRE(WIFEXITED(status));
		return WEXITSTATUS(status);
	}

	~dlopen_child()
	{
		if (pid > 0) {
			kill(pid, SIGKILL);
			waitpid(pid, nullptr, 0);
		}
		if (input >= 0)
			close(input);
		if (output >= 0)
			close(output);
	}
};

extern "C" __attribute__((noinline)) int
bpftime_dlopen_test_main_program_func(int value)
{
	asm volatile("" ::: "memory");
	return value + 1;
}

} // namespace

#if defined(__x86_64__)
// The text-segment transformer trampoline is only implemented on x86-64.
TEST_CASE("Preloaded transformer preserves host pthread keys",
	  "[agent][transformer][tls]")
{
	shm_fixture shm;
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		setenv("LD_PRELOAD", BPFTIME_AGENT_TRANSFORMER_LIBRARY, 1);
		setenv("AGENT_SO", BPFTIME_AGENT_LIBRARY, 1);
		unsetenv("BPFTIME_AGENT_USE_DLOPEN");
		// Isolate library loading from unrelated executable rewriting.
		setenv("BPFTIME_SKIP_TEXT_SEGMENT_TRACER", "1", 1);
		execl(BPFTIME_TRANSFORMER_PTHREAD_HELPER,
		      "transformer-pthread-key-helper", nullptr);
		_exit(127);
	}
	int status = 0;
	while (waitpid(child, &status, 0) < 0)
		REQUIRE(errno == EINTR);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

// Without CAP_SYS_RAWIO the transformer cannot map page zero and falls back
// to the low trampoline. A syscall tracepoint other than the memory syscalls
// must still fire there (#141).
TEST_CASE("Low syscall trampoline traces non-memory syscalls",
	  "[agent][transformer][syscall]")
{
	shm_fixture shm;
	REQUIRE(create_array_map(MAP_A_FD, "low_tramp_map") >= 0);
	REQUIRE(create_hit_prog(PROG_A_FD, MAP_A_FD, "low_tramp_prog",
				BPF_PROG_TYPE_TRACEPOINT) >= 0);
	// The tracefs-free ID of syscalls/sys_enter_getpgid.
	int perf_fd = bpftime_tracepoint_create(
		-1, -1, 0x40000000 + 2 * (SYS_getpgid + 1));
	REQUIRE(perf_fd >= 0);
	bpf_link_create_args args{};
	args.prog_fd = PROG_A_FD;
	args.target_fd = static_cast<uint32_t>(perf_fd);
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	REQUIRE(bpftime_link_create(-1, &args) >= 0);

	int ctrl_pipe[2];
	int out_pipe[2];
	REQUIRE(pipe(ctrl_pipe) == 0);
	REQUIRE(pipe(out_pipe) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(ctrl_pipe[1]);
		close(out_pipe[0]);
		dup2(out_pipe[1], STDOUT_FILENO);
		close(out_pipe[1]);
		// Fails harmlessly when not root; that run already lacks it.
		(void)prctl(PR_CAPBSET_DROP, 17 /* CAP_SYS_RAWIO */, 0, 0, 0);
		setenv("LD_PRELOAD", BPFTIME_AGENT_TRANSFORMER_LIBRARY, 1);
		setenv("AGENT_SO", BPFTIME_AGENT_LIBRARY, 1);
		unsetenv("BPFTIME_AGENT_USE_DLOPEN");
		unsetenv("BPFTIME_SKIP_TEXT_SEGMENT_TRACER");
		std::string fd_arg = std::to_string(ctrl_pipe[0]);
		execl(BPFTIME_AGENT_DLOPEN_HELPER,
		      "bpftime-agent-dlopen-helper",
		      BPFTIME_AGENT_DLOPEN_TARGET_LIB, fd_arg.c_str(), nullptr);
		_exit(127);
	}
	close(ctrl_pipe[0]);
	close(out_pipe[1]);
	REQUIRE(read_line(out_pipe[0]) == "ready");
	const uint64_t hits = read_map_value(MAP_A_FD);
	char cmd = 'q';
	REQUIRE(write(ctrl_pipe[1], &cmd, 1) == 1);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	close(ctrl_pipe[1]);
	close(out_pipe[0]);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	REQUIRE(hits >= 1);
}

#endif

TEST_CASE("Preload attaches on refresh after missing shared memory appears",
	  "[ipc][uprobe]")
{
	shm_fixture shm;
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	dlopen_child child(BPFTIME_AGENT_DLOPEN_TARGET_LIB, false,
			   BPFTIME_AGENT_LIBRARY, false, true);
	REQUIRE(read_line(child.output) == "ready");
	// Load before refresh so no later dlopen can attach the probe.
	child.command('l');
	const auto sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	const auto request = [&](const char *cmd) {
		int fd = agent_ipc_connect(child.pid, 2000);
		REQUIRE(fd >= 0);
		REQUIRE(agent_ipc_send(fd, cmd, strlen(cmd)));
		REQUIRE(shutdown(fd, SHUT_WR) == 0);
		REQUIRE(read_line(fd) == "ok");
		close(fd);
	};
	request("detach");
	child.command('u', "unset");

	shm.create();
	attach_dlopen_probe(MAP_A_FD, PROG_A_FD, "refresh_map", "refresh_prog",
			   sym);
	request("refresh ");
	child.command('u', "1");
	REQUIRE(read_map_value(MAP_A_FD) == 0);
	child.command('c');
	REQUIRE(read_map_value(MAP_A_FD) == 1);
	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE("Preload rejects a short segment without opening a refresh listener",
	  "[ipc][uprobe]")
{
	shm_fixture shm;
	bpftime_destroy_global_shm();
	REQUIRE(truncate(("/dev/shm/" + shm.name).c_str(), 1) == 0);
	dlopen_child child(BPFTIME_AGENT_DLOPEN_TARGET_LIB, false,
			   BPFTIME_AGENT_LIBRARY, false, true);
	REQUIRE(read_line(child.output) == "ready");
	int fd = agent_ipc_connect(child.pid, 2000);
	const int error = errno;
	REQUIRE(fd == -1);
	REQUIRE(error == ECONNREFUSED);
	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE(
	"Preloaded agent skips unmapped DSOs at startup and attaches them on dlopen without resetting active links",
	"[agent][dlopen]")
{
	shm_fixture shm;
	const auto initial_sym = dso_symbol_offset("libc.so.6", "getpgid");
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	attach_dlopen_probe(MAP_A_FD, PROG_A_FD, "dlopen_map_a",
			   "dlopen_prog_a", initial_sym);
	// Register the unmapped DSO uprobe BEFORE spawning the child so startup
	// exercises skipping unmapped modules without force-loading them.
	attach_dlopen_probe(MAP_B_FD, PROG_B_FD, "dlopen_map_b",
			   "dlopen_prog_b", late_sym);

	dlopen_child child(late_sym.path.c_str());
	REQUIRE(read_line(child.output) == "ready");
	REQUIRE(read_map_value(MAP_A_FD) == 1);
	REQUIRE(read_map_value(MAP_B_FD) == 0);

	child.command('l');
	REQUIRE(read_map_value(MAP_A_FD) == 2);
	REQUIRE(read_map_value(MAP_B_FD) == 1);

	child.command('c');
	REQUIRE(read_map_value(MAP_A_FD) == 3);
	REQUIRE(read_map_value(MAP_B_FD) == 2);

	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE(
	"Preloaded agent attaches uprobe links registered in SHM after startup on subsequent dlopen",
	"[agent][dlopen]")
{
	shm_fixture shm;
	const auto initial_sym = dso_symbol_offset("libc.so.6", "getpgid");
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	attach_dlopen_probe(MAP_A_FD, PROG_A_FD, "dlopen_post_map_a",
			   "dlopen_post_prog_a", initial_sym);

	dlopen_child child(late_sym.path.c_str());
	REQUIRE(read_line(child.output) == "ready");
	REQUIRE(read_map_value(MAP_A_FD) == 1);

	// Register the second uprobe link AFTER the child has already finished
	// startup with zero startup -ENOENT uprobes.
	attach_dlopen_probe(MAP_B_FD, PROG_B_FD, "dlopen_post_map_b",
			   "dlopen_post_prog_b", late_sym);

	child.command('l');
	REQUIRE(read_map_value(MAP_A_FD) == 2);
	REQUIRE(read_map_value(MAP_B_FD) == 1);

	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE(
	"Preloaded agent attaches canonical uprobe when child dlopens a symlink",
	"[agent][dlopen]")
{
	shm_fixture shm;
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	const std::string symlink_path = "/tmp/bpftime-dlopen-symlink-" +
					 std::to_string(getpid()) + ".so.1";
	unlink(symlink_path.c_str());
	REQUIRE(symlink(late_sym.path.c_str(), symlink_path.c_str()) == 0);
	struct symlink_cleanup {
		std::string path;
		~symlink_cleanup() { unlink(path.c_str()); }
	} guard{ symlink_path };

	// The link targets the canonical realpath; the child dlopens the alias.
	attach_dlopen_probe(MAP_A_FD, PROG_A_FD, "dlopen_symlink_map_a",
			   "dlopen_symlink_prog_a", late_sym);

	dlopen_child child(symlink_path.c_str());
	REQUIRE(read_line(child.output) == "ready");
	REQUIRE(read_map_value(MAP_A_FD) == 0);

	child.command('l');
	REQUIRE(read_map_value(MAP_A_FD) == 1);
	child.command('c');
	REQUIRE(read_map_value(MAP_A_FD) == 2);

	// A second link on the same canonical path, registered after the
	// symlink dlopen, attaches on the next dlopen and fires as well.
	attach_dlopen_probe(MAP_B_FD, PROG_B_FD, "dlopen_symlink_map_b",
			   "dlopen_symlink_prog_b", late_sym);
	child.command('l');
	REQUIRE(read_map_value(MAP_A_FD) == 3);
	REQUIRE(read_map_value(MAP_B_FD) == 1);

	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE(
	"Late attach gate attaches a pending main-program uprobe with an empty module name",
	"[agent][dlopen]")
{
	using namespace bpftime;
	using namespace bpftime::attach;
	shm_fixture shm;
	REQUIRE(create_array_map(MAP_A_FD, "dlopen_main_map") >= 0);
	REQUIRE(create_hit_prog(PROG_A_FD, MAP_A_FD, "dlopen_main_prog") >= 0);

	std::unique_ptr<bpftime_attach_ctx,decltype(&bpftime_ctx_destroy)> ctx(bpftime_attach_ctx_create(),bpftime_ctx_destroy);
	REQUIRE((attach::backend<attach::frida_attach_impl,uprobe_attach_private_data, ATTACH_UPROBE >(ctx.get())!=nullptr));
	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),nullptr) == 0);

	// "" names the main program; the link is pending until the next pass.
	void *base = get_module_base_addr("");
	REQUIRE(base != nullptr);
	create_uprobe_link(
		PROG_A_FD, "",
		(uintptr_t)&bpftime_dlopen_test_main_program_func -
			(uintptr_t)base);
	REQUIRE(bpftime_attach_ctx_attach_uninstantiated(ctx.get()) == 0);
	REQUIRE(bpftime_dlopen_test_main_program_func(1) == 2);
	REQUIRE(read_map_value(MAP_A_FD) == 1);

	bpftime_attach_ctx_detach_all(ctx.get());
	bpftime_ctx_run(ctx.get(),5,-1);
}

TEST_CASE("dlopen expands ORIGIN relative to the caller even when filtered",
	  "[agent][dlopen]")
{
	shm_fixture shm;
	// The build puts the interposer and the caller in the same directory.
	// Load through a symlink elsewhere to give them distinct origins.
	char dir[] = "/tmp/bpftime-origin-XXXXXX";
	REQUIRE(mkdtemp(dir));
	const std::string preload = std::string(dir) + "/preload.so";
	REQUIRE(symlink(BPFTIME_AGENT_LIBRARY, preload.c_str()) == 0);
	struct cleanup {
		const char *dir, *link;
		~cleanup()
		{
			unlink(link);
			rmdir(dir);
		}
	} guard{ dir, preload.c_str() };
	const auto sym = dso_symbol_offset(BPFTIME_AGENT_DLOPEN_TARGET_LIB,
					   "bpftime_dlopen_target_func");
	attach_dlopen_probe(MAP_A_FD, PROG_A_FD, "origin_map", "origin_prog",
			    sym);
	for (bool skip : { false, true }) {
		std::string path = skip ? "${ORIGIN}" : "$ORIGIN";
		path += strrchr(BPFTIME_AGENT_DLOPEN_TARGET_LIB, '/');
		dlopen_child child(path.c_str(), true, preload.c_str(), skip);
		REQUIRE(read_line(child.output) == "ready");
		child.command('l');
		REQUIRE(child.wait_exit() == 0);
		REQUIRE(read_map_value(MAP_A_FD) == 1);
	}
}

TEST_CASE("Preloaded agent dlopen finds a bare name through the caller's RUNPATH",
	  "[agent][dlopen]")
{
	shm_fixture shm;
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	attach_dlopen_probe(MAP_B_FD, PROG_B_FD, "dlopen_map_b",
			   "dlopen_prog_b", late_sym);

	dlopen_child child(late_sym.path.c_str(), true);
	REQUIRE(read_line(child.output) == "ready");
	// The helper loads the library by bare name; only its RUNPATH ($ORIGIN)
	// finds it, and the uprobe attaches on that dlopen.
	// A second bare-name load exercises the RTLD_NOLOAD already-loaded path.
	child.command('n');
	CHECK(read_map_value(MAP_B_FD) == 1);
	child.command('n');
	CHECK(read_map_value(MAP_B_FD) == 2);
	REQUIRE(child.wait_exit() == 0);
}
#endif
