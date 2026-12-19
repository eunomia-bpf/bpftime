// BPF_PROG_TEST_RUN on a program the syscall server loaded into shared
// memory runs it in the loader process (#210, #325). Before, the command
// went to the kernel with a bpftime handle fd and failed.

#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <linux/bpf.h>
#include <string>
#include <unistd.h>
#include <vector>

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

TEST_CASE("BPF_PROG_TEST_RUN caches tail-call targets per call and drops them on return",
	  "[syscall-server][prog-test-run]")
{
	shm_fixture fixture;
	syscall_context ctx;

	union bpf_attr map_attr {};
	map_attr.map_type = BPF_MAP_TYPE_PROG_ARRAY;
	map_attr.key_size = sizeof(uint32_t);
	map_attr.value_size = sizeof(uint32_t);
	map_attr.max_entries = 8;
	int prog_array_fd = (int)ctx.handle_sysbpf(BPF_MAP_CREATE, &map_attr,
						   sizeof(map_attr));
	REQUIRE(prog_array_fd >= 0);

	char license[] = "GPL";
	auto load_prog = [&](const std::vector<struct bpf_insn> &insns) {
		union bpf_attr load {};
		load.prog_type = BPF_PROG_TYPE_KPROBE;
		load.insn_cnt = (uint32_t)insns.size();
		load.insns = (uint64_t)(uintptr_t)insns.data();
		load.license = (uint64_t)(uintptr_t)license;
		return (int)ctx.handle_sysbpf(BPF_PROG_LOAD, &load,
					      sizeof(load));
	};

	auto make_hop = [&](int32_t next_idx) {
		// *(u64 *)r1 += 1; bpf_tail_call(r1, prog_array_fd, next_idx); return 0
		return std::vector<struct bpf_insn>{
			{ (uint8_t)(BPF_LDX | BPF_MEM | BPF_DW), BPF_REG_0,
			  BPF_REG_1, 0, 0 },
			{ (uint8_t)(BPF_ALU64 | BPF_ADD | BPF_K), BPF_REG_0, 0,
			  0, 1 },
			{ (uint8_t)(BPF_STX | BPF_MEM | BPF_DW), BPF_REG_1,
			  BPF_REG_0, 0, 0 },
			{ (uint8_t)(BPF_LD | BPF_IMM | BPF_DW), BPF_REG_2,
			  BPF_PSEUDO_MAP_FD, 0, prog_array_fd },
			{ 0, 0, 0, 0, 0 },
			{ (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K), BPF_REG_3, 0,
			  0, next_idx },
			{ (uint8_t)(BPF_JMP | BPF_CALL), 0, 0, 0, 12 },
			{ (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K), BPF_REG_0, 0,
			  0, 0 },
			{ (uint8_t)(BPF_JMP | BPF_EXIT), 0, 0, 0, 0 },
		};
	};

	auto make_leaf = [&](int32_t delta) {
		// *(u64 *)r1 += delta; return *(u64 *)r1
		return std::vector<struct bpf_insn>{
			{ (uint8_t)(BPF_LDX | BPF_MEM | BPF_DW), BPF_REG_0,
			  BPF_REG_1, 0, 0 },
			{ (uint8_t)(BPF_ALU64 | BPF_ADD | BPF_K), BPF_REG_0, 0,
			  0, delta },
			{ (uint8_t)(BPF_STX | BPF_MEM | BPF_DW), BPF_REG_1,
			  BPF_REG_0, 0, 0 },
			{ (uint8_t)(BPF_JMP | BPF_EXIT), 0, 0, 0, 0 },
		};
	};

	constexpr uint32_t kHops = 5;
	int entry_fd = load_prog(make_hop(0));
	REQUIRE(entry_fd >= 0);
	std::vector<int> target_fds(kHops, -1);
	for (uint32_t i = 0; i < kHops; i++) {
		target_fds[i] = load_prog(i + 1 < kHops ? make_hop((int32_t)(i + 1)) :
							  make_leaf(1));
		REQUIRE(target_fds[i] >= 0);
		uint32_t key = i;
		uint32_t val = (uint32_t)target_fds[i];
		union bpf_attr upd {};
		upd.map_fd = prog_array_fd;
		upd.key = (uint64_t)(uintptr_t)&key;
		upd.value = (uint64_t)(uintptr_t)&val;
		REQUIRE(ctx.handle_sysbpf(BPF_MAP_UPDATE_ELEM, &upd,
					  sizeof(upd)) == 0);
	}

	uint64_t in[16] = {};
	uint64_t out[16] = {};
	union bpf_attr run {};
	run.test.prog_fd = entry_fd;
	run.test.repeat = 1000;
	run.test.ctx_in = (uint64_t)(uintptr_t)in;
	run.test.ctx_size_in = sizeof(in);
	run.test.ctx_out = (uint64_t)(uintptr_t)out;
	run.test.ctx_size_out = sizeof(out);
	REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run, sizeof(run)) == 0);
	REQUIRE(run.test.retval == (kHops + 1) * run.test.repeat);
	REQUIRE(out[0] == (kHops + 1) * run.test.repeat);

	// Closing and reloading the leaf (potentially reusing the same fd slot)
	// must execute the new program on the next BPF_PROG_TEST_RUN call.
	const int old_leaf_fd = target_fds.back();
	REQUIRE(ctx.handle_close(old_leaf_fd) == 0);
	int new_leaf_fd = load_prog(make_leaf(10));
	REQUIRE(new_leaf_fd >= 0);
	target_fds.back() = new_leaf_fd;
	{
		uint32_t key = kHops - 1;
		uint32_t val = (uint32_t)new_leaf_fd;
		union bpf_attr upd {};
		upd.map_fd = prog_array_fd;
		upd.key = (uint64_t)(uintptr_t)&key;
		upd.value = (uint64_t)(uintptr_t)&val;
		REQUIRE(ctx.handle_sysbpf(BPF_MAP_UPDATE_ELEM, &upd,
					  sizeof(upd)) == 0);
	}

	out[0] = 0;
	run.test.repeat = 1;
	REQUIRE(ctx.handle_sysbpf(BPF_PROG_TEST_RUN, &run, sizeof(run)) == 0);
	REQUIRE(run.test.retval == kHops + 10);
	REQUIRE(out[0] == kHops + 10);

	for (int fd : target_fds)
		REQUIRE(ctx.handle_close(fd) == 0);
	REQUIRE(ctx.handle_close(entry_fd) == 0);
	REQUIRE(ctx.handle_close(prog_array_fd) == 0);
}

#ifdef ENABLE_BPFTIME_VERIFIER
TEST_CASE("STRICT load skips the CPU verifier for GPU kprobes",
	  "[syscall-server][prog-load]")
{
	shm_fixture fixture;
	// start_up() rebuilds config from env on the first syscall.
	setenv("BPFTIME_VERIFIER_LEVEL", "STRICT", 1);
	syscall_context ctx;
	bpftime::bpftime_set_runtime_config(
		{ .verifier_mode = bpftime::BPFTIME_VERIFIER_STRICT });
	char license[] = "GPL";
	auto load = [&](const bpf_insn *i, uint32_t n) {
		bpf_attr a{};
		a.prog_type = BPF_PROG_TYPE_KPROBE;
		a.insn_cnt = n;
		a.insns = (uint64_t)(uintptr_t)i;
		a.license = (uint64_t)(uintptr_t)license;
		return (int)ctx.handle_sysbpf(BPF_PROG_LOAD, &a, sizeof(a));
	};
	// The GPU helper skips the CPU verifier; an unknown CPU helper and a
	// pseudo call still reach it and fail.
	const bpf_insn gpu[2] = {
		{ BPF_JMP | BPF_CALL, 0, 0, 0, 503 },
		{ BPF_JMP | BPF_EXIT, 0, 0, 0, 0 }
	};
	const bpf_insn bad[2] = {
		{ BPF_JMP | BPF_CALL, 0, 0, 0, 999 },
		{ BPF_JMP | BPF_EXIT, 0, 0, 0, 0 }
	};
	const bpf_insn pseudo[2] = {
		{ BPF_JMP | BPF_CALL, 0, BPF_PSEUDO_CALL, 0, 503 },
		{ BPF_JMP | BPF_EXIT, 0, 0, 0, 0 }
	};
	REQUIRE(load(gpu, 2) >= 0);
	REQUIRE(load(bad, 2) == -1);
	REQUIRE(errno == EINVAL);
	REQUIRE(load(pseudo, 2) == -1);
	REQUIRE(errno == EINVAL);
	unsetenv("BPFTIME_VERIFIER_LEVEL");
}
#endif
#endif
