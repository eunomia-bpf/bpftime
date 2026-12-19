/* SPDX-License-Identifier: MIT
 *
 * Coverage for the zero-configuration sys_enter raw tracepoint emulation:
 *
 *  - in userspace mode BPF_RAW_TRACEPOINT_OPEN("sys_enter") is emulated by
 *    default, without requiring BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET;
 *  - an explicit positive offset overrides the default;
 *  - an explicit "0" and unhandled names keep passing the syscall through to
 *    the kernel instead of returning the emulated file fd;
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
#include <linux/filter.h>
#include <sys/syscall.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <linux/bpf.h>
#include <fcntl.h>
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
		if (initialized) {
			bpftime_destroy_global_shm();
			bpftime_remove_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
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
load_raw_prog(syscall_context &ctx, const bpf_insn *code, size_t insn_cnt)
{
	union bpf_attr attr {
		.prog_type = BPF_PROG_TYPE_RAW_TRACEPOINT,
		.insn_cnt = (uint32_t)insn_cnt,
		.insns = reinterpret_cast<uint64_t>(code),
		.license = reinterpret_cast<uint64_t>("GPL"),
	};
	int prog = ctx.handle_sysbpf(BPF_PROG_LOAD, &attr, sizeof(attr));
	REQUIRE(prog >= 0);
	REQUIRE(bpftime_is_prog_fd(prog));
	return prog;
}

int
open_raw_tracepoint(syscall_context &ctx, const char *name)
{
	bpf_insn code[] = { BPF_MOV64_IMM(BPF_REG_0, 0),
			    BPF_EXIT_INSN() };
	int prog = load_raw_prog(ctx, code, std::size(code));
	union bpf_attr attr {};
	attr.raw_tracepoint = {
		.name = reinterpret_cast<uint64_t>(name),
		.prog_fd = (uint32_t)prog
	};
	int fd = ctx.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr,
				   sizeof(attr));
	const int saved = errno;
	ctx.handle_close(prog);
	errno = saved;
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

// A kernel bpf fd is an anonymous inode; a rejected syscall returns -1.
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
	require_passthrough_not_emulated(
		open_raw_tracepoint(ctx, "bpftime_unknown_event"));
}

TEST_CASE("unhandled events keep native dispatch for non-bpftime fds",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context ctx;
	prime_syscall_startup(ctx);

	// Match the native bpf call with the same arguments. The kernel checks
	// the program fd before resolving the event name, so a privileged
	// runner can return EBADF while an unprivileged one returns EPERM. The
	// emulator forwards the unhandled event and must reproduce the exact
	// kernel result instead of synthesizing a program-fd error.
	union bpf_attr attr{};
	attr.raw_tracepoint.name =
		reinterpret_cast<uint64_t>("bpftime_unknown_event");
	int ordinary = open("/dev/null", O_RDONLY);
	REQUIRE(ordinary >= 0);
	const uint32_t prog_fds[] = { UINT32_MAX, (uint32_t)ordinary };
	for (uint32_t prog_fd : prog_fds) {
		attr.raw_tracepoint.prog_fd = prog_fd;
		errno = 0;
		long native_ret = ::syscall(__NR_bpf,
					    (long)BPF_RAW_TRACEPOINT_OPEN,
					    (long)(uintptr_t)&attr,
					    (long)sizeof(attr));
		int native_errno = errno;
		errno = 0;
		REQUIRE(ctx.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr,
					  sizeof(attr)) == native_ret);
		REQUIRE(errno == native_errno);
	}
	close(ordinary);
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
namespace {
// Stores args[1], one pt_regs field and the attach cookie into the map slot.
int
load_observed_prog(syscall_context &server, int map_fd, int arg_offset)
{
	bpf_insn code[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_RAW_INSN(BPF_LD | BPF_DW | BPF_IMM, BPF_REG_1,
			      BPF_PSEUDO_MAP_FD, 0, map_fd),
		{},
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(BPF_FUNC_map_lookup_elem),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 10),
		BPF_LDX_MEM(BPF_DW, BPF_REG_1, BPF_REG_6, 8),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_1, 0),
		BPF_LDX_MEM(BPF_DW, BPF_REG_3, BPF_REG_6, 0),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, arg_offset),
		BPF_LDX_MEM(BPF_DW, BPF_REG_1, BPF_REG_3, 0),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_1, 8),
		BPF_MOV64_REG(BPF_REG_7, BPF_REG_0),
		BPF_MOV64_IMM(BPF_REG_1, 0),
		BPF_EMIT_CALL(BPF_FUNC_get_attach_cookie),
		BPF_STX_MEM(BPF_DW, BPF_REG_7, BPF_REG_0, 16),
		BPF_MOV64_IMM(BPF_REG_0, 0), BPF_EXIT_INSN(),
	};
	return load_raw_prog(server, code, std::size(code));
}
} // namespace

TEST_CASE("raw tracepoint links execute programs with pt_regs contexts",
	  "[syscall-server][raw-tracepoint]")
{
	using namespace bpftime;
	using namespace bpftime::attach;
	shm_test_fixture fixture;
	clear_analysis_env();
	syscall_context server;
	prime_syscall_startup(server);
	bpf_map_attr map_attr{ .type = BPF_MAP_TYPE_ARRAY, .key_size = 4,
			       .value_size = 24, .max_ents = 1 };
	constexpr uint64_t raw_link_cookie = 0x5a17c0001ULL;
	int maps[2], links[2], prog = -1;
	union bpf_attr attr{};
	attr.raw_tracepoint = {
		.name = reinterpret_cast<uint64_t>("sys_enter"),
		.prog_fd = UINT32_MAX,
	};
	REQUIRE(server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr,
				     sizeof(attr)) == -1);
	REQUIRE(errno == EBADF);
	auto require_open_error = [&](int expected) {
		errno = 0;
		REQUIRE(server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr,
					     sizeof(attr)) == -1);
		REQUIRE(errno == expected);
	};
	for (int i = 0; i < 2; ++i) {
		maps[i] = bpftime_maps_create(-1, "raw_observed", map_attr);
		REQUIRE(maps[i] >= 0);
#if defined(__x86_64__)
		const int arg_offset =
			i ? offsetof(pt_regs, ax) : offsetof(pt_regs, di);
#else
		const int arg_offset = offsetof(pt_regs, regs);
#endif
		prog = load_observed_prog(server, maps[i], arg_offset);
		attr.raw_tracepoint = {
			.name = reinterpret_cast<uint64_t>(
				i ? "sys_exit" : "sys_enter"),
			.prog_fd = (uint32_t)prog,
			.cookie = i ? 0 : raw_link_cookie,
		};
		if (i == 0) {
			// A map descriptor is a valid fd but not a raw
			// tracepoint program, and an unmapped name pointer
			// must fail with EFAULT instead of being dereferenced.
			attr.raw_tracepoint.prog_fd = (uint32_t)maps[i];
			require_open_error(EINVAL);
			attr.raw_tracepoint.prog_fd = (uint32_t)prog;
			attr.raw_tracepoint.name = 1;
			require_open_error(EFAULT);
			attr.raw_tracepoint.name =
				reinterpret_cast<uint64_t>("sys_enter");
		}
		links[i] = server.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN,
						&attr, sizeof(attr));
		REQUIRE(links[i] >= 0);
		REQUIRE(server.handle_close(prog) == 0);
		REQUIRE(bpftime_is_prog_fd(prog));
	}
	bpf_attach_ctx context;
	auto impl = std::make_unique<syscall_trace_attach_impl>();
	auto *dispatcher = impl.get();
	dispatcher->set_original_syscall_function(
		+[](int64_t nr, int64_t a, int64_t b, int64_t c,
		    int64_t d, int64_t e, int64_t f, int64_t, int64_t,
		    int64_t) -> int64_t {
			long ret = ::syscall(nr, a, b, c, d, e, f);
			return ret == -1 ? -errno : ret;
		});
	context.register_attach_impl(
		{ ATTACH_SYSCALL_RAW_TRACEPOINT }, std::move(impl),
		[](std::string_view sv, int &err) {
			auto data = std::make_unique<
				syscall_trace_attach_private_data>();
			err = data->initialize_from_string(sv);
			return data;
		});
	REQUIRE(context.init_attach_ctx_from_handlers(
			runtime_config{ .jit_enabled = true }) == 0);
	REQUIRE(dispatcher->dispatch_syscall(SYS_write, 999999, 0, 0,
					     0, 0, 0) == -EBADF);
	for (int i = 0; i < 2; ++i)
		REQUIRE(server.handle_close(links[i]) == 0);
	REQUIRE_FALSE(bpftime_is_prog_fd(prog));
	uint32_t key = 0;
	for (int i = 0; i < 2; ++i) {
		auto *v = static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(maps[i], &key));
		REQUIRE(v != nullptr);
		REQUIRE(v[0] == (i ? uint64_t(-EBADF) : uint64_t(SYS_write)));
		REQUIRE(v[1] == (i ? uint64_t(-EBADF) : 999999));
		if (i == 0)
			REQUIRE(v[2] == raw_link_cookie);
		bpftime_close(maps[i]);
		close(maps[i]);
	}
}
#endif
#endif
