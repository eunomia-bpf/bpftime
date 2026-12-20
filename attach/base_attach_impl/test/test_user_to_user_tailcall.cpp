#include "bpftime_helper_group.hpp"
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm.hpp"
#include <catch2/catch_test_macros.hpp>
#include <linux/filter.h>
#include <array>
#include <unit-test/common_def.hpp>

using namespace bpftime;

static const int PROG_ARRAY_MAP_FD = 1001;
namespace
{
// Creates the per-test shared memory and its PROG_ARRAY map, and restores a
// valid empty global object on teardown so later tests never touch the unmapped
// segment.
struct tailcall_fixture {
	test_shm_name shm_name;
	shm_remove remover;
	int map_fd;
	tailcall_fixture(const char *base, int map_fd)
		: shm_name(base), remover(shm_name), map_fd(map_fd)
	{
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		REQUIRE(bpftime_maps_create(
				map_fd, "prog_array",
				bpftime::bpf_map_attr{
					.type = (int)bpftime::bpf_map_type::
						BPF_MAP_TYPE_PROG_ARRAY,
					.key_size = 4,
					.value_size = 4,
					.max_ents = 4 }) >= 0);
	}
	~tailcall_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
	}
};
int make_target(int fd, const ebpf_inst *insns, size_t cnt, const char *name,
		bpftime::bpf_prog_type type =
			bpftime::bpf_prog_type::BPF_PROG_TYPE_SOCKET_FILTER)
{
	return bpftime_progs_create(fd, insns, cnt, name, (int)type);
}
void load_prog(bpftime_prog &prog, bool jit = false)
{
	REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(jit) == 0);
}
// r2 = PROG_ARRAY fd; r3 = 0; tail_call; fallthrough marker 0xdead; exit.
struct basic_caller {
	bpf_insn insns[6] = { BPF_LD_IMM64_RAW_FULL(2, 0, 0, 0,
						    PROG_ARRAY_MAP_FD, 0),
			      BPF_MOV64_IMM(3, 0), BPF_EMIT_CALL(0x0c),
			      BPF_MOV64_IMM(0, 0xdead), BPF_EXIT_INSN() };
};
} // namespace

TEST_CASE("Test tail calling from userspace to userspace")
{
	static const int TARGET_FD = 1002;
	tailcall_fixture fixture("BPFTIME_USER_TO_USER_TAIL_CALL_TEST_SHM",
				 PROG_ARRAY_MAP_FD);
	struct bpf_insn target_insn[] = { BPF_MOV64_IMM(0, 0x1234),
					  BPF_EXIT_INSN() };
	REQUIRE(make_target(TARGET_FD, (const ebpf_inst *)target_insn, 2,
			    "tail_call_target") >= 0);
	int key = 0, value = TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	basic_caller caller;
	bpftime_prog prog((const ebpf_inst *)caller.insns,
			  std::size(caller.insns), "tail_call_caller");
	load_prog(prog);
	uint64_t ret = 0;
	int ctx = 0;
	REQUIRE(prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret) >= 0);
	REQUIRE(ret == 0x1234);
	bpftime_close(TARGET_FD); // A missing slot must resolve to nullptr.
	REQUIRE(bpftime_map_lookup_elem(PROG_ARRAY_MAP_FD, &key) == nullptr);
}

TEST_CASE(
	"Test tail call bounds entry context copies but preserves replacement contexts")
{
	static const int WORD_TARGET_FD = 1003, ZERO_TARGET_FD = 1004;
	static const int TAIL_TARGET_FD = 1005, ALIAS_ZERO_TARGET_FD = 1006;
	tailcall_fixture fixture("BPFTIME_TAIL_CALL_CTX_BOUNDS_TEST_SHM",
				 PROG_ARRAY_MAP_FD);
	struct bpf_insn word_target_insn[] = { BPF_LDX_MEM(BPF_W, 0, 1, 0),
					       BPF_EXIT_INSN() };
	struct bpf_insn zero_target_insn[] = { BPF_LDX_MEM(BPF_W, 0, 1, 8),
					       BPF_EXIT_INSN() };
	REQUIRE(make_target(WORD_TARGET_FD, (const ebpf_inst *)word_target_insn,
			    2, "tail_call_word_target") >= 0);
	REQUIRE(make_target(ZERO_TARGET_FD, (const ebpf_inst *)zero_target_insn,
			    2, "tail_call_zero_target") >= 0);
	basic_caller caller;
	bpftime_prog prog((const ebpf_inst *)caller.insns,
			  std::size(caller.insns), "tail_call_caller");
	load_prog(prog);
	struct bpf_insn tail_target_insn[] = { BPF_LDX_MEM(BPF_W, 0, 1, 60),
					       BPF_EXIT_INSN() };
	REQUIRE(make_target(TAIL_TARGET_FD, (const ebpf_inst *)tail_target_insn,
			    2, "tail_call_tail_target") >= 0);
	// Caller ignoring the entry ctx and tail-calling with a 64-byte
	// replacement ctx on its own stack.
	struct bpf_insn replacement_caller_insn[] = {
		BPF_MOV64_IMM(6, 0x41424344),
		BPF_STX_MEM(BPF_W, 10, 6, -0x40),
		BPF_STX_MEM(BPF_W, 10, 6, -0x4),
		BPF_MOV64_REG(1, 10),
		BPF_ALU64_IMM(BPF_ADD, 1, -0x40),
		BPF_LD_IMM64_RAW_FULL(2, 0, 0, 0, PROG_ARRAY_MAP_FD, 0),
		BPF_MOV64_IMM(3, 0),
		BPF_EMIT_CALL(0x0c),
		BPF_MOV64_IMM(0, 0xdead),
		BPF_EXIT_INSN(),
	};
	bpftime_prog replacement_prog(
		(const ebpf_inst *)replacement_caller_insn,
		std::size(replacement_caller_insn),
		"tail_call_replacement_caller");
	load_prog(replacement_prog);
	struct bpf_insn alias_zero_target_insn[] = {
		BPF_LDX_MEM(BPF_W, 0, 1, 4), BPF_EXIT_INSN()
	};
	REQUIRE(make_target(ALIAS_ZERO_TARGET_FD,
			    (const ebpf_inst *)alias_zero_target_insn, 2,
			    "tail_call_alias_zero_target") >= 0);
	// Caller tail-calling with an interior alias r1 = entry + 4.
	struct bpf_insn alias_caller_insn[] = {
		BPF_MOV64_REG(1, 1),
		BPF_ALU64_IMM(BPF_ADD, 1, 4),
		BPF_LD_IMM64_RAW_FULL(2, 0, 0, 0, PROG_ARRAY_MAP_FD, 0),
		BPF_MOV64_IMM(3, 0),
		BPF_EMIT_CALL(0x0c),
		BPF_MOV64_IMM(0, 0xdead),
		BPF_EXIT_INSN(),
	};
	bpftime_prog alias_prog((const ebpf_inst *)alias_caller_insn,
				std::size(alias_caller_insn),
				"tail_call_alias_caller");
	load_prog(alias_prog);
	int key = 0, value = WORD_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	// Exact 4-byte heap block: ASan poisons every byte past the fourth, so
	// an unconditional 64-byte memcpy would abort.
	int *small_ctx = new int(0x2a);
	uint64_t ret = 0;
	REQUIRE(prog.bpftime_prog_exec(small_ctx, sizeof(int), &ret) >= 0);
	REQUIRE(ret == 0x2a);
	delete small_ctx;
	value = ZERO_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0); // Tail of the 64-byte context is zero-filled.
	int stack_ctx = 0x2a;
	REQUIRE(prog.bpftime_prog_exec(&stack_ctx, sizeof(stack_ctx), &ret) >=
		0);
	REQUIRE(ret == 0);
	value = TAIL_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0); // Replacement ctx is never truncated.
	int entry_ctx = 0x2a;
	REQUIRE(replacement_prog.bpftime_prog_exec(
			&entry_ctx, sizeof(entry_ctx), &ret) >= 0);
	REQUIRE(ret == 0x41424344);
	value = WORD_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	REQUIRE(replacement_prog.bpftime_prog_exec(
			&entry_ctx, sizeof(entry_ctx), &ret) >= 0);
	REQUIRE(ret == 0x41424344);
	int *entry8 = new int[2]{ 0x11111111, 0x22222222 }; // Exact 8-byte heap
							    // block.
	value = WORD_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	REQUIRE(alias_prog.bpftime_prog_exec(entry8, 2 * sizeof(int), &ret) >=
		0);
	REQUIRE(ret == 0x22222222);
	value = ALIAS_ZERO_TARGET_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	REQUIRE(alias_prog.bpftime_prog_exec(entry8, 2 * sizeof(int), &ret) >=
		0);
	REQUIRE(ret == 0);
	delete[] entry8;
	struct bpf_insn large_target[] = { BPF_LDX_MEM(BPF_DW, 0, 1, 248),
					   BPF_ST_MEM(BPF_W, 1, 0, 0x1357),
					   BPF_EXIT_INSN() };
	REQUIRE(make_target(1007, (const ebpf_inst *)large_target, 3,
			    "tail_call_large_context",
			    bpftime::bpf_prog_type::BPF_PROG_TYPE_PERF_EVENT) >=
		0);
	value = 1007;
	REQUIRE(bpftime_map_update_elem(PROG_ARRAY_MAP_FD, &key, &value, 0) >=
		0);
	for (bool jit : { false, true }) {
		auto config = bpftime_get_runtime_config();
		config.jit_enabled = jit;
		bpftime_set_runtime_config(std::move(config));
		REQUIRE(prog.bpftime_prog_unload() == 0);
		REQUIRE(prog.bpftime_prog_load(jit) == 0);
		std::array<uint64_t, 32> large{};
		large.back() = 0x12345678;
		REQUIRE(prog.bpftime_prog_exec(large.data(), sizeof(large),
					       &ret) == 0);
		REQUIRE(ret == large.back());
		REQUIRE(large.front() == 0x1357);
	}
}

TEST_CASE(
	"Tail-call depth cap is 32 on foreground threads and 128 on collector threads")
{
	constexpr int DEPTH_PA_FD = 1010, DEPTH_HOP_FD = 1011;
	tailcall_fixture fixture("BPFTIME_TAIL_CALL_DEPTH_CAP_TEST_SHM",
				 DEPTH_PA_FD);
	// Hop over ctx {remaining, count}: count down, count up, tail-call
	// itself; return count at 0 or -1 on cap rejection.
	const struct bpf_insn hop[] = {
		BPF_LDX_MEM(BPF_DW, 6, 1, 0), BPF_JMP_IMM(BPF_JEQ, 6, 0, 10),
		BPF_ALU64_IMM(BPF_SUB, 6, 1), BPF_STX_MEM(BPF_DW, 1, 6, 0),
		BPF_LDX_MEM(BPF_DW, 7, 1, 8), BPF_ALU64_IMM(BPF_ADD, 7, 1),
		BPF_STX_MEM(BPF_DW, 1, 7, 8), BPF_MOV64_IMM(2, DEPTH_PA_FD),
		BPF_MOV64_IMM(3, 0),	      BPF_EMIT_CALL(0x0c),
		BPF_MOV64_IMM(0, -1),	      BPF_EXIT_INSN(),
		BPF_LDX_MEM(BPF_DW, 0, 1, 8), BPF_EXIT_INSN(),
	};
	REQUIRE(make_target(DEPTH_HOP_FD, (const ebpf_inst *)hop,
			    std::size(hop), "depth_cap_hop",
			    bpftime::bpf_prog_type::BPF_PROG_TYPE_PERF_EVENT) >=
		0);
	int key = 0, val = DEPTH_HOP_FD;
	REQUIRE(bpftime_map_update_elem(DEPTH_PA_FD, &key, &val, 0) >= 0);
	auto run_chain = [&](bool jit, uint64_t hops, uint64_t &count) {
		auto config = bpftime_get_runtime_config();
		config.jit_enabled = jit;
		bpftime_set_runtime_config(std::move(config));
		bpftime_prog chain_prog((const ebpf_inst *)hop, std::size(hop),
					"depth_cap_entry");
		load_prog(chain_prog, jit);
		// 80-byte host context (> the 64-byte tail-call scratch) keeps
		// the buffer in place across hops.
		uint64_t ctx[10] = { hops, 0 }, ret = 0;
		REQUIRE(chain_prog.bpftime_prog_exec(ctx, sizeof(ctx), &ret) ==
			0);
		count = ctx[1];
		return ret;
	};
	for (bool jit : { false, true }) {
		uint64_t count = 0;
		REQUIRE(run_chain(jit, 32, count) == 32);
		REQUIRE(count == 32);
		REQUIRE(static_cast<int64_t>(run_chain(jit, 33, count)) == -1);
		REQUIRE(count == 33);
		perf_sample_override ov{
			getpid(), 0, 0, 0, nullptr, 0, nullptr
		};
		struct ov_guard {
			const perf_sample_override *prev;
			~ov_guard()
			{
				current_perf_sample_override = prev;
			}
		} guard{ current_perf_sample_override };
		current_perf_sample_override = &ov;
		REQUIRE(run_chain(jit, 128, count) == 128);
		REQUIRE(count == 128);
		REQUIRE(static_cast<int64_t>(run_chain(jit, 129, count)) == -1);
		REQUIRE(count == 129);
	}
}
