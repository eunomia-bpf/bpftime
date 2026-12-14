// BPF_PROG_TEST_RUN on a program the syscall server loaded into shared
// memory runs it in the loader process (#210, #325). Before, the command
// went to the kernel with a bpftime handle fd and failed.

#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include <cerrno>
#include <cstdint>
#include <linux/bpf.h>
#include <string>
#include <unistd.h>

namespace
{
struct shm_fixture {
	shm_fixture()
	{
		const std::string name =
			"bpftime_prog_test_run_" + std::to_string(getpid());
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
	}
};
} // namespace

TEST_CASE("BPF_PROG_TEST_RUN runs a bpftime program on ctx_in or data_in",
	  "[syscall-server][prog-test-run]")
{
	shm_fixture fixture;
	syscall_context ctx;

	// r0 = *(u64 *)(r1 + 0); r0 += 1; exit
	struct bpf_insn insns[3] = {
		{ .code = (uint8_t)(BPF_LDX | BPF_MEM | BPF_DW),
		  .dst_reg = BPF_REG_0,
		  .src_reg = BPF_REG_1,
		  .off = 0,
		  .imm = 0 },
		{ .code = (uint8_t)(BPF_ALU64 | BPF_ADD | BPF_K),
		  .dst_reg = BPF_REG_0,
		  .src_reg = 0,
		  .off = 0,
		  .imm = 1 },
		{ .code = (uint8_t)(BPF_JMP | BPF_EXIT),
		  .dst_reg = 0,
		  .src_reg = 0,
		  .off = 0,
		  .imm = 0 },
	};
	char license[] = "GPL";
	union bpf_attr load {};
	load.prog_type = BPF_PROG_TYPE_KPROBE;
	load.insn_cnt = 3;
	load.insns = (uint64_t)(uintptr_t)insns;
	load.license = (uint64_t)(uintptr_t)license;
	int prog_fd = (int)ctx.handle_sysbpf(BPF_PROG_LOAD, &load, sizeof(load));
	REQUIRE(prog_fd >= 0);

	uint64_t in = 41;
	union bpf_attr run {};
	run.test.prog_fd = prog_fd;
	run.test.repeat = 5;

	SECTION("ctx_in")
	{
		run.test.ctx_in = (uint64_t)(uintptr_t)&in;
		run.test.ctx_size_in = sizeof(in);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == 0);
		REQUIRE(run.test.retval == 42);
	}

	SECTION("data_in")
	{
		run.test.data_in = (uint64_t)(uintptr_t)&in;
		run.test.data_size_in = sizeof(in);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == 0);
		REQUIRE(run.test.retval == 42);
	}

	SECTION("an output buffer of the other kind is rejected")
	{
		uint64_t out = 0;
		run.test.ctx_in = (uint64_t)(uintptr_t)&in;
		run.test.ctx_size_in = sizeof(in);
		run.test.data_out = (uint64_t)(uintptr_t)&out;
		run.test.data_size_out = sizeof(out);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == -1);
		REQUIRE(errno == EINVAL);
	}

	SECTION("flags are rejected")
	{
		run.test.ctx_in = (uint64_t)(uintptr_t)&in;
		run.test.ctx_size_in = sizeof(in);
		run.test.flags = 1;
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == -1);
		REQUIRE(errno == EINVAL);
	}
	REQUIRE(in == 41);
	REQUIRE(ctx.handle_close(prog_fd) == 0);
}

TEST_CASE("BPF_PROG_TEST_RUN copies the buffer back to data_out or ctx_out",
	  "[syscall-server][prog-test-run]")
{
	shm_fixture fixture;
	syscall_context ctx;

	// *(u64 *)(r1 + 0) = 7; r0 = 0; exit
	struct bpf_insn insns[3] = {
		{ .code = (uint8_t)(BPF_ST | BPF_MEM | BPF_DW),
		  .dst_reg = BPF_REG_1,
		  .src_reg = 0,
		  .off = 0,
		  .imm = 7 },
		{ .code = (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K),
		  .dst_reg = BPF_REG_0,
		  .src_reg = 0,
		  .off = 0,
		  .imm = 0 },
		{ .code = (uint8_t)(BPF_JMP | BPF_EXIT),
		  .dst_reg = 0,
		  .src_reg = 0,
		  .off = 0,
		  .imm = 0 },
	};
	char license[] = "GPL";
	union bpf_attr load {};
	load.prog_type = BPF_PROG_TYPE_KPROBE;
	load.insn_cnt = 3;
	load.insns = (uint64_t)(uintptr_t)insns;
	load.license = (uint64_t)(uintptr_t)license;
	int prog_fd = (int)ctx.handle_sysbpf(BPF_PROG_LOAD, &load, sizeof(load));
	REQUIRE(prog_fd >= 0);

	uint64_t in[2] = { 1, 2 };
	uint64_t out[2] = { 0, 0 };
	union bpf_attr run {};
	run.test.prog_fd = prog_fd;

	SECTION("data_out receives the data the program wrote")
	{
		run.test.data_in = (uint64_t)(uintptr_t)in;
		run.test.data_size_in = sizeof(in);
		run.test.data_out = (uint64_t)(uintptr_t)out;
		run.test.data_size_out = sizeof(out);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == 0);
		REQUIRE(out[0] == 7);
		REQUIRE(out[1] == 2);
		REQUIRE(run.test.data_size_out == sizeof(in));
	}

	SECTION("a short data_out gets what fits and ENOSPC")
	{
		run.test.data_in = (uint64_t)(uintptr_t)in;
		run.test.data_size_in = sizeof(in);
		run.test.data_out = (uint64_t)(uintptr_t)out;
		run.test.data_size_out = sizeof(out[0]);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == -1);
		REQUIRE(errno == ENOSPC);
		REQUIRE(out[0] == 7);
		REQUIRE(out[1] == 0);
		REQUIRE(run.test.data_size_out == sizeof(in));
		REQUIRE(run.test.retval == 0);
	}

	SECTION("ctx_out receives the context the program wrote")
	{
		run.test.ctx_in = (uint64_t)(uintptr_t)in;
		run.test.ctx_size_in = sizeof(in);
		run.test.ctx_out = (uint64_t)(uintptr_t)out;
		run.test.ctx_size_out = sizeof(out);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == 0);
		REQUIRE(out[0] == 7);
		REQUIRE(out[1] == 2);
		REQUIRE(run.test.ctx_size_out == sizeof(in));
	}

	SECTION("a short ctx_out gets what fits and ENOSPC")
	{
		run.test.ctx_in = (uint64_t)(uintptr_t)in;
		run.test.ctx_size_in = sizeof(in);
		run.test.ctx_out = (uint64_t)(uintptr_t)out;
		run.test.ctx_size_out = sizeof(out[0]);
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == -1);
		REQUIRE(errno == ENOSPC);
		REQUIRE(out[0] == 7);
		REQUIRE(out[1] == 0);
		REQUIRE(run.test.ctx_size_out == sizeof(in));
	}

	SECTION("a zero ctx_size_out copies nothing and reports ENOSPC")
	{
		run.test.ctx_in = (uint64_t)(uintptr_t)in;
		run.test.ctx_size_in = sizeof(in);
		run.test.ctx_out = (uint64_t)(uintptr_t)out;
		REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run,
					  sizeof(run)) == -1);
		REQUIRE(errno == ENOSPC);
		REQUIRE(out[0] == 0);
		REQUIRE(run.test.ctx_size_out == sizeof(in));
	}
	// The caller's input buffers are never written.
	REQUIRE(in[0] == 1);
	REQUIRE(ctx.handle_close(prog_fd) == 0);
}
#endif
