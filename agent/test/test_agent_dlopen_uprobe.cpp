/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include <catch2/catch_test_macros.hpp>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__)) && \
	BPFTIME_HAVE_FRIDA_ATTACH
#include "shm_allocation_test_paths.hpp"
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpf_attach_ctx.hpp"
#include "uprobe_attach_private_data.hpp"
#include "frida_attach_utils.hpp"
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
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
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
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime::shm_holder.global_shared_memory.set_runtime_config(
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
	// Read the real mapped path and load bias from the link map. A
	// soname such as libc.so.6 can be mapped under a versioned file
	// name (libc-2.31.so), which a /proc/self/maps basename grep misses.
	struct link_map *lm = nullptr;
	REQUIRE(dlinfo(handle, RTLD_DI_LINKMAP, &lm) == 0);
	REQUIRE(lm != nullptr);
	REQUIRE(lm->l_name[0] != '\0');
	std::string mapped_path = lm->l_name;
	uint64_t offset = reinterpret_cast<uint64_t>(sym) -
			  static_cast<uint64_t>(lm->l_addr);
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

void create_map_and_prog(int map_fd, int prog_fd, const char *name)
{
	REQUIRE(create_array_map(map_fd, name) >= 0);
	REQUIRE(create_hit_prog(prog_fd, map_fd, name) >= 0);
}

std::pair<int, int> create_uprobe_link(int prog_fd, const char *lib_path,
				       uint64_t offset)
{
	int perf_fd =
		bpftime_uprobe_create(-1, -1, lib_path, offset, false, 0);
	REQUIRE(perf_fd >= 0);
	bpf_link_create_args args{};
	args.prog_fd = prog_fd;
	args.target_fd = static_cast<uint32_t>(perf_fd);
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	int link_fd = bpftime_link_create(-1, &args);
	REQUIRE(link_fd >= 0);
	return { perf_fd, link_fd };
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

	dlopen_child(const char *lib_path, bool clear_ld_library_path = false)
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
			setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
			if (clear_ld_library_path)
				unsetenv("LD_LIBRARY_PATH");
			unsetenv("BPFTIME_ENABLE_AGENT_IPC");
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

	void command(char cmd)
	{
		REQUIRE(write(input, &cmd, 1) == 1);
		REQUIRE(read_line(output) == "done");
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
	// A volatile, stack-backed body keeps the function large enough for the
	// Frida trampoline in Release; an empty-ish body collapses to a 4-byte
	// lea/ret and fails with GUM_ATTACH_WRONG_SIGNATURE.
	volatile int acc = value;
	acc = acc + 1;
	return acc;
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

TEST_CASE(
	"Preloaded agent dlopen attaches startup-pending uprobes and ignores links registered after startup",
	"[agent][dlopen]")
{
	shm_fixture shm;
	const auto initial_sym = dso_symbol_offset("libc.so.6", "getpgid");
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	create_map_and_prog(MAP_A_FD, PROG_A_FD, "dlopen_map_a");
	create_uprobe_link(PROG_A_FD, initial_sym.path.c_str(),
			   initial_sym.offset);

	SECTION("startup-pending links attach from the private snapshot after their SHM handlers are deleted")
	{
		create_map_and_prog(MAP_B_FD, PROG_B_FD, "dlopen_map_b");
		// Both registered before the child, so startup snapshots them.
		create_uprobe_link(PROG_B_FD,
				   "/nonexistent/bpftime_missing_optional_target.so",
				   0x10);
		const auto [late_perf_fd, late_link_fd] = create_uprobe_link(
			PROG_B_FD, late_sym.path.c_str(), late_sym.offset);
		dlopen_child child(late_sym.path.c_str());
		REQUIRE(read_line(child.output) == "ready");
		REQUIRE(read_map_value(MAP_A_FD) == 1);
		// Delete the SHM handlers: dlopen() must use the private snapshot.
		bpftime_close(late_link_fd);
		bpftime_close(late_perf_fd);

		child.command('l');
		REQUIRE(read_map_value(MAP_A_FD) == 2);
		REQUIRE(read_map_value(MAP_B_FD) == 1);
		child.command('c');
		REQUIRE(read_map_value(MAP_A_FD) == 3);
		REQUIRE(read_map_value(MAP_B_FD) == 2);
		REQUIRE(child.wait_exit() == 0);
	}
	SECTION("links registered after startup are not scanned on dlopen")
	{
		dlopen_child child(late_sym.path.c_str());
		REQUIRE(read_line(child.output) == "ready");
		REQUIRE(read_map_value(MAP_A_FD) == 1);
		create_map_and_prog(MAP_B_FD, PROG_B_FD, "dlopen_post_map_b");
		create_uprobe_link(PROG_B_FD, late_sym.path.c_str(),
				   late_sym.offset);
		child.command('l');
		REQUIRE(read_map_value(MAP_A_FD) == 2);
		REQUIRE(read_map_value(MAP_B_FD) == 0);
		REQUIRE(child.wait_exit() == 0);
	}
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

	create_map_and_prog(MAP_A_FD, PROG_A_FD, "dlopen_symlink_map_a");
	create_map_and_prog(MAP_B_FD, PROG_B_FD, "dlopen_symlink_map_b");
	// Both target the canonical realpath; the child dlopens the alias.
	create_uprobe_link(PROG_A_FD, late_sym.path.c_str(), late_sym.offset);
	create_uprobe_link(PROG_B_FD, late_sym.path.c_str(), late_sym.offset);

	dlopen_child child(symlink_path.c_str());
	REQUIRE(read_line(child.output) == "ready");
	REQUIRE(read_map_value(MAP_A_FD) == 0);
	REQUIRE(read_map_value(MAP_B_FD) == 0);

	child.command('l');
	REQUIRE(read_map_value(MAP_A_FD) == 1);
	REQUIRE(read_map_value(MAP_B_FD) == 1);
	child.command('c');
	REQUIRE(read_map_value(MAP_A_FD) == 2);
	REQUIRE(read_map_value(MAP_B_FD) == 2);

	REQUIRE(child.wait_exit() == 0);
}

TEST_CASE(
	"Startup scan attaches a main-program uprobe with an empty module name",
	"[agent][dlopen]")
{
	using namespace bpftime;
	using namespace bpftime::attach;
	shm_fixture shm;
	create_map_and_prog(MAP_A_FD, PROG_A_FD, "dlopen_main_map");

	// "" names the main program, always treated as mapped.
	REQUIRE(frida_attach_impl().is_module_mapped(""));
	bpf_attach_ctx ctx;
	ctx.register_attach_impl(
		{ ATTACH_UPROBE }, std::make_unique<frida_attach_impl>(),
		[](const std::string_view &sv, int &err) {
			std::unique_ptr<attach_private_data> data =
				std::make_unique<uprobe_attach_private_data>();
			if (int e = data->initialize_from_string(sv); e < 0) {
				err = e;
				return std::unique_ptr<attach_private_data>();
			}
			return data;
		});

	void *base = get_module_base_addr("");
	REQUIRE(base != nullptr);
	// Mapped empty name attaches directly, not via pending_uprobes.
	create_uprobe_link(
		PROG_A_FD, "",
		(uintptr_t)&bpftime_dlopen_test_main_program_func -
			(uintptr_t)base);

	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	REQUIRE(ctx.init_attach_ctx_from_handlers(config) == 0);
	REQUIRE(bpftime_dlopen_test_main_program_func(1) == 2);
	REQUIRE(read_map_value(MAP_A_FD) == 1);
}

TEST_CASE("Preloaded agent dlopen finds a bare name through the caller's RUNPATH",
	  "[agent][dlopen]")
{
	shm_fixture shm;
	const auto late_sym = dso_symbol_offset(
		BPFTIME_AGENT_DLOPEN_TARGET_LIB, "bpftime_dlopen_target_func");
	create_map_and_prog(MAP_B_FD, PROG_B_FD, "dlopen_prog_b");
	create_uprobe_link(PROG_B_FD, late_sym.path.c_str(), late_sym.offset);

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

TEST_CASE(
	"Pending uprobe scan dedups an unmapped module and retries a same-named failure in one pass",
	"[agent][dlopen]")
{
	using namespace bpftime;
	using namespace bpftime::attach;
	struct scripted_attach_impl final : public base_attach_impl {
		const char *unmapped_path = nullptr;
		int attach_calls = 0;
		int detach_by_id(int) override { return 0; }
		int create_attach_with_ebpf_callback(
			ebpf_run_callback &&, const attach_private_data &, int)
			override
		{ return ++attach_calls, allocate_id(); }
		bool is_module_mapped(const char *m) const override
		{
			return !unmapped_path ||
			       std::strcmp(unmapped_path, m) != 0;
		}
	};
	shm_fixture shm;
	create_map_and_prog(MAP_A_FD, PROG_A_FD, "dlopen_compact_map");
	// z attaches and drops; x stays unmapped; y:1 fails while y:2
	// (same module name) still attaches in this pass.
	constexpr const char *x = "/nonexistent/bpftime_pc_x.so";
	constexpr const char *y = "/nonexistent/bpftime_pc_y.so";
	create_uprobe_link(PROG_A_FD, "/nonexistent/bpftime_pc_z.so", 0);
	create_uprobe_link(PROG_A_FD, x, 0);
	create_uprobe_link(PROG_A_FD, y, 1);
	create_uprobe_link(PROG_A_FD, y, 2);
	auto impl = std::make_unique<scripted_attach_impl>();
	auto *impl_ptr = impl.get();
	bpf_attach_ctx ctx;
	bool startup = true;
	ctx.register_attach_impl(
		{ ATTACH_UPROBE }, std::move(impl),
		[&](const std::string_view &sv, int &err)
			-> std::unique_ptr<attach_private_data> {
			if (startup) {
				err = -ENOENT;
				return nullptr;
			}
			if (sv == "/nonexistent/bpftime_pc_y.so:1") {
				err = -EINVAL;
				return nullptr;
			}
			err = 0;
			return std::make_unique<uprobe_attach_private_data>();
		});
	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	REQUIRE(ctx.init_attach_ctx_from_handlers(config) == 0);
	REQUIRE(ctx.has_pending_uprobes());

	startup = false;
	impl_ptr->unmapped_path = x;
	REQUIRE(ctx.attach_pending_uprobes() == 0);
	// z and y:2 attach; x stays unmapped and y:1 retries on a later pass.
	REQUIRE(impl_ptr->attach_calls == 2);
	REQUIRE(ctx.has_pending_uprobes());
}
#endif
