/* SPDX-License-Identifier: MIT
 *
 * Coverage for the zero-configuration sys_enter raw tracepoint emulation:
 *
 *  - in userspace mode BPF_RAW_TRACEPOINT_OPEN("sys_enter") is emulated by
 *    default, without requiring BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET;
 *  - an explicit positive offset overrides the default;
 *  - an explicit "0" and unhandled names keep passing the syscall
 *    through to the kernel instead of returning the emulated file fd;
 *  - a system_analysis BPF_MAP_LOOKUP_ELEM is completed with the effective
 *    pt_regs offset, including the built-in default when no env is set.
 */
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include "bpf_attach_ctx.hpp"
#include "syscall_trace_attach_impl.hpp"
#include "bpftime_pt_regs.hpp"
#include <sys/syscall.h>
#include <fcntl.h>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <linux/bpf.h>
#include <sys/stat.h>
#include <unistd.h>

namespace
{
// Mirrors the private layout in syscall_context.cpp.
struct system_analysis_compat_value {
	uint64_t address;
	uint32_t pid;
	int32_t error;
	uint8_t code[128];
};

constexpr unsigned long DEFAULT_PTREGS_OFFSET = 4096;
constexpr uint64_t STACK_BASE = 1ULL << 20;

struct shm_test_fixture {
	std::string shm_name;
	bool initialized = false;

	shm_test_fixture()
	{
		WARN("Raw tracepoint fixture entry");
		shm_name = "bpftime-ptregs-test-" + std::to_string(getpid());
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(),
				1) == 0);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		initialized = true;
	}

	~shm_test_fixture()
	{
		WARN("Raw tracepoint phase: fixture teardown");
		if (initialized) {
			bpftime_destroy_global_shm();
			WARN("Raw tracepoint phase: shared memory destroyed");
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		WARN("Raw tracepoint phase: fixture teardown complete");
	}
};

void
clear_analysis_env()
{
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET");
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_ADDRESS");
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET");
	unsetenv("BPFTIME_RUN_WITH_KERNEL");
}

int
open_raw_tracepoint(syscall_context &ctx, const char *name)
{
	bpf_insn code[] = {
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .imm = 0 },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	union bpf_attr attr {};
	attr.license = reinterpret_cast<uint64_t>("GPL");
	attr.prog_type = BPF_PROG_TYPE_RAW_TRACEPOINT;
	attr.insns = reinterpret_cast<uint64_t>(code);
	attr.insn_cnt = 2;
	int prog = ctx.handle_sysbpf(BPF_PROG_LOAD, &attr, sizeof(attr));
	REQUIRE(prog >= 0);
	REQUIRE(bpftime_is_prog_fd(prog));
	attr = {};
	attr.raw_tracepoint.name = reinterpret_cast<uint64_t>(name);
	attr.raw_tracepoint.prog_fd = prog;
	int fd = ctx.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr));
	int saved_errno = errno;
	ctx.handle_close(prog);
	errno = saved_errno;
	return fd;
}

// The first userspace syscall triggers syscall-server startup, whose
// begin_new_session() clears all pre-existing shm map handlers. Run one
// benign emulated syscall before creating analysis maps so the map handler
// survives, matching production ordering where collector startup precedes
// any workload map creation.
void
prime_syscall_startup(syscall_context &ctx)
{
	int fd = open_raw_tracepoint(ctx, "sys_enter");
	REQUIRE(fd >= 0);
	ctx.handle_close(fd);
}

// The emulated handle backs an unlinked regular file, while a kernel
// bpf fd is an anonymous inode and a rejected syscall returns -1.
void
require_passthrough_not_emulated(int fd)
{
	if (fd >= 0) {
		struct stat st {};
		REQUIRE(fstat(fd, &st) == 0);
		REQUIRE_FALSE(S_ISREG(st.st_mode));
		close(fd);
	} else {
		// Unprivileged runners reject with EPERM; privileged CI
		// containers reach prog_fd/name validation (EBADF/EINVAL/ENOENT).
		REQUIRE((errno == EPERM || errno == EBADF ||
			 errno == EINVAL || errno == ENOENT));
	}
}

int
create_analysis_map()
{
	bpftime::bpf_map_attr attr{};
	attr.type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = sizeof(system_analysis_compat_value);
	attr.max_ents = 1;
	int fd = bpftime_maps_create(-1, "system_analysis", attr);
	REQUIRE(fd >= 0);
	return fd;
}

system_analysis_compat_value
lookup_analysis(syscall_context &ctx, int map_fd)
{
	system_analysis_compat_value result{};
	union bpf_attr attr {};
	uint32_t key = 0;
	attr.map_fd = static_cast<uint32_t>(map_fd);
	attr.key = reinterpret_cast<uint64_t>(&key);
	attr.value = reinterpret_cast<uint64_t>(&result);
	REQUIRE(ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &attr, sizeof(attr)) ==
		0);
	return result;
}
} // namespace

TEST_CASE("sys_enter raw tracepoint is emulated by default in userspace mode",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context ctx;

	int fd = open_raw_tracepoint(ctx, "sys_enter");
	REQUIRE(fd >= 0);
	struct stat st {};
	REQUIRE(fstat(fd, &st) == 0);
	REQUIRE(S_ISREG(st.st_mode));
	ctx.handle_close(fd);
}

TEST_CASE("explicit positive pt_regs offset stays honored",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	REQUIRE(setenv("BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET", "8192", 1) ==
		0);
	syscall_context ctx;

	int fd = open_raw_tracepoint(ctx, "sys_enter");
	REQUIRE(fd >= 0);
	struct stat st {};
	REQUIRE(fstat(fd, &st) == 0);
	REQUIRE(S_ISREG(st.st_mode));
	ctx.handle_close(fd);
}

TEST_CASE("pt_regs offset zero disables the raw tracepoint emulation",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	REQUIRE(setenv("BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET", "0", 1) == 0);
	syscall_context ctx;

	errno = 0;
	require_passthrough_not_emulated(open_raw_tracepoint(ctx, "sys_enter"));
}

TEST_CASE("unhandled raw tracepoints pass through",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context ctx;

	errno = 0;
	require_passthrough_not_emulated(open_raw_tracepoint(ctx, "bpftime_unknown_event"));
}

TEST_CASE("system_analysis lookup uses the default pt_regs offset without env",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context ctx;
	prime_syscall_startup(ctx);

	int map_fd = create_analysis_map();
	system_analysis_compat_value seed{};
	seed.pid = 4321;
	seed.address = 512;
	uint32_t key = 0;
	REQUIRE(bpftime_map_update_elem(map_fd, &key, &seed, 0) == 0);

	system_analysis_compat_value result = lookup_analysis(ctx, map_fd);
	REQUIRE(result.pid == 0);
	REQUIRE(result.error == 0);
	REQUIRE(result.address == STACK_BASE + DEFAULT_PTREGS_OFFSET);
	uint64_t encoded_stack_base = 0;
	memcpy(&encoded_stack_base, result.code, sizeof(encoded_stack_base));
	REQUIRE(encoded_stack_base == STACK_BASE);
}

TEST_CASE("system_analysis lookup honors an explicit pt_regs offset",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	REQUIRE(setenv("BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET", "8192", 1) ==
		0);
	syscall_context ctx;
	prime_syscall_startup(ctx);

	int map_fd = create_analysis_map();
	system_analysis_compat_value seed{};
	seed.pid = 4321;
	seed.address = 512;
	uint32_t key = 0;
	REQUIRE(bpftime_map_update_elem(map_fd, &key, &seed, 0) == 0);

	system_analysis_compat_value result = lookup_analysis(ctx, map_fd);
	REQUIRE(result.pid == 0);
	REQUIRE(result.error == 0);
	REQUIRE(result.address == STACK_BASE + 8192);
}

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("raw syscall links execute BPF with register contexts and retain programs",
	  "[syscall-server][raw-tracepoint]")
{
	using namespace bpftime;
	using namespace bpftime::attach;
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context server;
	WARN("Raw tracepoint phase: startup");
	prime_syscall_startup(server);
	bpf_map_attr map_attr {};
	map_attr.type = BPF_MAP_TYPE_ARRAY;
	map_attr.key_size = 4;
	map_attr.value_size = 32;
	map_attr.max_ents = 1;
	int maps[2], links[2];
	for (int i = 0; i < 2; ++i) {
		maps[i] = bpftime_maps_create(-1, "raw_observed", map_attr);
		REQUIRE(maps[i] >= 0);
#if defined(__x86_64__)
		const int arg_offset = i ? offsetof(bpftime::pt_regs, ax) :
					   offsetof(bpftime::pt_regs, di);
#else
		constexpr int arg_offset = offsetof(bpftime::pt_regs, regs);
#endif
		// Save raw args[1], entry argument / exit register, count and cookie.
		bpf_insn code[] = {
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 6, .src_reg = 1 },
			{ .code = BPF_LD | BPF_DW | BPF_IMM, .dst_reg = 1, .src_reg = BPF_PSEUDO_MAP_FD, .imm = maps[i] },
			{},
			{ .code = BPF_ST | BPF_W | BPF_MEM, .dst_reg = 10, .off = -4, .imm = 0 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 2, .src_reg = 10 },
			{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = 2, .imm = -4 },
			{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_map_lookup_elem },
			{ .code = BPF_JMP | BPF_JEQ | BPF_K, .dst_reg = 0, .off = 19, .imm = 0 },
			{ .code = BPF_LDX | BPF_DW | BPF_MEM, .dst_reg = 1, .src_reg = 6, .off = 8 },
			{ .code = BPF_STX | BPF_DW | BPF_MEM, .dst_reg = 0, .src_reg = 1 },
			{ .code = BPF_LDX | BPF_DW | BPF_MEM, .dst_reg = 3, .src_reg = 6 },
			{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = 3, .imm = arg_offset },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 1, .src_reg = 10 },
			{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = 1, .imm = -16 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .dst_reg = 2, .imm = 8 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 7, .src_reg = 0 },
			{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_probe_read_kernel },
			{ .code = BPF_LDX | BPF_DW | BPF_MEM, .dst_reg = 1, .src_reg = 10, .off = -16 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 0, .src_reg = 7 },
			{ .code = BPF_STX | BPF_DW | BPF_MEM, .dst_reg = 0, .src_reg = 1, .off = 8 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .dst_reg = 1, .imm = 1 },
			{ .code = BPF_STX | BPF_DW | BPF_ATOMIC, .dst_reg = 0, .src_reg = 1, .off = 16, .imm = BPF_ADD },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 7, .src_reg = 0 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = 1, .src_reg = 6 },
			{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_get_attach_cookie },
			{ .code = BPF_STX | BPF_DW | BPF_MEM, .dst_reg = 7, .src_reg = 0, .off = 24 },
			{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .imm = 0 },
			{ .code = BPF_JMP | BPF_EXIT },
		};
		union bpf_attr attr {};
		attr.prog_type = BPF_PROG_TYPE_RAW_TRACEPOINT;
		attr.license = reinterpret_cast<uint64_t>("GPL");
		attr.insns = reinterpret_cast<uint64_t>(code);
		attr.insn_cnt = std::size(code);
		int prog = server.handle_sysbpf(BPF_PROG_LOAD, &attr, sizeof(attr));
		REQUIRE(prog >= 0);
		attr = {};
		attr.raw_tracepoint.name = reinterpret_cast<uint64_t>(i ? "sys_exit" : "sys_enter");
		attr.raw_tracepoint.prog_fd = prog;
		attr.raw_tracepoint.cookie = 0x1234 + i;
		if (i == 0) {
			attr.raw_tracepoint.prog_fd = UINT32_MAX;
			int invalid = server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr));
			int error = errno;
			if (invalid >= 0)
				server.handle_close(invalid);
			REQUIRE(invalid == -1);
			REQUIRE(error == EBADF);
			attr.raw_tracepoint.prog_fd = maps[i];
			REQUIRE(server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr)) == -1);
			REQUIRE(errno == EINVAL);
			attr.raw_tracepoint.prog_fd = prog;
			attr.raw_tracepoint.name = 1;
			REQUIRE(server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr)) == -1);
			REQUIRE(errno == EFAULT);
			attr.raw_tracepoint.name = reinterpret_cast<uint64_t>("sys_enter");
		}
		links[i] = server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr));
		REQUIRE(links[i] >= 0);
		REQUIRE((fcntl(links[i], F_GETFD) & FD_CLOEXEC) != 0);
		REQUIRE(server.handle_close(prog) == 0);
		REQUIRE(server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr)) == -1);
		REQUIRE(errno == EBADF);
		REQUIRE(server.handle_close(prog) == -1);
		REQUIRE(errno == EBADF);
	}
	WARN("Raw tracepoint phase: links created");
	bpf_attach_ctx context;
	auto impl = std::make_unique<syscall_trace_attach_impl>();
	auto *dispatcher = impl.get();
	dispatcher->set_original_syscall_function(
		+[](int64_t nr, int64_t a, int64_t b, int64_t c, int64_t d,
		    int64_t e, int64_t f, int64_t, int64_t, int64_t) -> int64_t {
			long ret = ::syscall(nr, a, b, c, d, e, f);
			return ret == -1 ? -errno : ret;
		});
	context.register_attach_impl({10}, std::move(impl),
		[](const std::string_view &sv, int &err) -> std::unique_ptr<attach_private_data> {
			auto data = std::make_unique<syscall_trace_attach_private_data>();
			err = data->initialize_from_string(sv);
			return data;
		});
	runtime_config config;
	config.jit_enabled = true;
	WARN("Raw tracepoint phase: initialize attach context");
	REQUIRE(context.init_attach_ctx_from_handlers(config) == 0);
	WARN("Raw tracepoint phase: first dispatch");
	REQUIRE(dispatcher->dispatch_syscall(SYS_write, 999999, 0, 0, 0, 0, 0) == -EBADF);
	WARN("Raw tracepoint phase: concurrent dispatch");
	std::atomic<bool> valid{true};
	std::vector<std::thread> workers;
	for (int n = 0; n < 4; ++n)
		workers.emplace_back([&] {
			for (int n = 0; n < 100; ++n)
				if (dispatcher->dispatch_syscall(SYS_write, 999999, 0, 0, 0, 0, 0) != -EBADF)
					valid.store(false);
		});
	for (auto &worker : workers)
		worker.join();
	REQUIRE(valid.load());
	WARN("Raw tracepoint phase: validate and close links");
	uint32_t key = 0;
	for (int i = 0; i < 2; ++i) {
		uint64_t observed[4] {};
		const void *value = bpftime_map_lookup_elem(maps[i], &key);
		REQUIRE(value != nullptr);
		memcpy(observed, value, sizeof(observed));
		REQUIRE(observed[0] == (i ? uint64_t(-EBADF) : uint64_t(SYS_write)));
		REQUIRE(observed[1] == (i ? uint64_t(-EBADF) : 999999));
		REQUIRE(observed[2] == 401);
		REQUIRE(observed[3] == uint64_t{0x1234} + i);
		REQUIRE(server.handle_close(links[i]) == 0);
	}
	WARN("Raw tracepoint phase: descriptor reuse");
	int reused = open_raw_tracepoint(server, "sys_enter");
	WARN("Raw tracepoint phase: descriptor reopened");
	REQUIRE(reused == links[0]);
	REQUIRE(dispatcher->dispatch_syscall(SYS_write, 999999, 0, 0, 0, 0, 0) == -EBADF);
	WARN("Raw tracepoint phase: stale callbacks checked");
	REQUIRE(server.handle_close(reused) == 0);
	WARN("Raw tracepoint phase: reused descriptor closed");
	for (int i = 0; i < 2; ++i) {
		uint64_t observed[4] {};
		const void *value = bpftime_map_lookup_elem(maps[i], &key);
		REQUIRE(value != nullptr);
		memcpy(observed, value, sizeof(observed));
		REQUIRE(observed[2] == 401);
		bpftime_close(maps[i]);
		close(maps[i]);
	}
	WARN("Raw tracepoint phase: body complete");
}
#endif
#endif
