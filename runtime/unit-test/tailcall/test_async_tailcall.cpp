/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "platform_utils.hpp"
#include "syscall-server/perf_event_sampler.hpp"
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <linux/filter.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace bpftime;

namespace
{
struct scoped_env {
	std::string name;
	bool had_prev = false;
	std::string prev;
	scoped_env(const char *k, const char *v) : name(k)
	{
		if (const char *old = std::getenv(k)) {
			had_prev = true;
			prev = old;
		}
		if (v)
			setenv(k, v, 1);
		else
			unsetenv(k);
	}
	~scoped_env()
	{
		if (had_prev)
			setenv(name.c_str(), prev.c_str(), 1);
		else
			unsetenv(name.c_str());
	}
};

struct scoped_async_shm {
	struct restore_guard {
		~restore_guard()
		{
			reload_agent_bootstrap_config_from_env();
			bpftime_initialize_global_shm(
				shm_open_type::SHM_NO_CREATE);
		}
	};
	restore_guard restore_after_env;
	std::string name;
	scoped_env env_shm;
	scoped_env env_rules;
	scoped_env env_queue;
	scoped_env env_stack;
	scoped_async_shm(const char *tag, const char *rules, const char *qsize,
			 const char *ssize)
		: name(std::string(tag) + "-" + std::to_string(getpid())),
		  env_shm("BPFTIME_GLOBAL_SHM_NAME", name.c_str()),
		  env_rules("BPFTIME_ASYNC_TAIL_CALL", rules),
		  env_queue("BPFTIME_ASYNC_TAIL_CALL_QUEUE_SIZE", qsize),
		  env_stack("BPFTIME_ASYNC_TAIL_CALL_STACK_SIZE", ssize)
	{
		reload_agent_bootstrap_config_from_env();
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~scoped_async_shm()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
	}
};

static int register_all_helpers(bpftime_prog &prog)
{
	if (bpftime_helper_group::get_kernel_utils_helper_group()
		    .add_helper_group_to_prog(&prog) != 0)
		return -1;
	if (bpftime_helper_group::get_shm_maps_helper_group()
		    .add_helper_group_to_prog(&prog) != 0)
		return -1;
	return 0;
}
} // namespace

TEST_CASE("Async tail_call preserves expanded vCPU PERCPU_ARRAY handoff and userspace ABI",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallPercpuShm", "async_worker:1", "32",
			     "4096");
	const int real_cpus = bpftime_possible_cpus();
	REQUIRE(shm_holder.global_shared_memory.has_async_tail_call_ring());
	REQUIRE(bpftime_vcpu_slot_count() == real_cpus + 32);

	constexpr int PERCPU_FD = 1101;
	constexpr int PROG_ARR_FD = 1102;
	constexpr int OUT_ARR_FD = 1103;
	constexpr int WORKER_FD = 1104;

	REQUIRE(bpftime_maps_create(
			PERCPU_FD, "scratch",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PERCPU_ARRAY,
					       .key_size = 4,
					       .value_size = 64,
					       .max_ents = 1 }) >= 0);
	REQUIRE(bpftime_map_value_size_from_syscall(PERCPU_FD) ==
		static_cast<uint32_t>(real_cpus * 64));

	REQUIRE(bpftime_maps_create(
			PROG_ARR_FD, "progs",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PROG_ARRAY,
					       .key_size = 4,
					       .value_size = 4,
					       .max_ents = 4 }) >= 0);
	REQUIRE(bpftime_maps_create(
			OUT_ARR_FD, "out",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_ARRAY,
					       .key_size = 4,
					       .value_size = 8,
					       .max_ents = 64 }) >= 0);

	struct bpf_insn worker_insns[] = {
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 12),
		BPF_LDX_MEM(BPF_DW, BPF_REG_6, BPF_REG_0, 0),
		BPF_LDX_MEM(BPF_W, BPF_REG_7, BPF_REG_0, 8),
		BPF_ALU64_IMM(BPF_XOR, BPF_REG_6, 0x5a5a),
		BPF_STX_MEM(BPF_W, BPF_REG_10, BPF_REG_7, -8),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_6, -16),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -8),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -16),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			WORKER_FD, (const ebpf_inst *)worker_insns,
			sizeof(worker_insns) / sizeof(worker_insns[0]),
			"async_worker",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	int idx0 = 0, wfd = WORKER_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &idx0, &wfd, 0) == 0);

	struct bpf_insn entry_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 10),
		BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_6, 0),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_7, 0),
		BPF_LDX_MEM(BPF_W, BPF_REG_7, BPF_REG_6, 8),
		BPF_STX_MEM(BPF_W, BPF_REG_0, BPF_REG_7, 8),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 0),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0xdead),
		BPF_EXIT_INSN(),
	};
	bpftime_prog entry((const ebpf_inst *)entry_insns,
			   sizeof(entry_insns) / sizeof(entry_insns[0]),
			   "entry_prog");
	REQUIRE(register_all_helpers(entry) == 0);
	REQUIRE(entry.bpftime_prog_load(false) == 0);

	struct test_ctx {
		uint64_t tag;
		uint32_t out_key;
		uint32_t pad;
	};
	test_ctx c1{ 0x11110001ULL, 1, 0 };
	test_ctx c2{ 0x22220002ULL, 2, 0 };
	uint64_t ret = 99;
	REQUIRE(entry.bpftime_prog_exec(&c1, sizeof(c1), &ret) == 0);
	REQUIRE(ret == 0);
	REQUIRE(entry.bpftime_prog_exec(&c2, sizeof(c2), &ret) == 0);
	REQUIRE(ret == 0);

	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 2);
	REQUIRE(ring->consumed.load() == 0);
	REQUIRE(ring->slots[0].vcpu >= 0);
	REQUIRE(ring->slots[1].vcpu >= 0);
	REQUIRE(ring->slots[0].vcpu != ring->slots[1].vcpu);
	uint32_t k1 = 1, k2 = 2;
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &k1)) == 0);
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &k2)) == 0);

	software_perf_event_sampler collector;
	REQUIRE(collector.drain_async_tail_calls() == 2);
	REQUIRE(ring->consumed.load() == 2);
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &k1)) ==
		(0x11110001ULL ^ 0x5a5a));
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &k2)) ==
		(0x22220002ULL ^ 0x5a5a));

	auto *vlocks = shm_holder.global_shared_memory.get_vcpu_locks();
	REQUIRE(vlocks->async_in_flight[ring->slots[0].vcpu].v.load() == 0);
	REQUIRE(vlocks->async_in_flight[ring->slots[1].vcpu].v.load() == 0);
}

TEST_CASE("Async tail_call honors prog:nth and #index:nth hop thresholds",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallNthShm", "step_prog*:3,#2:1", "16",
			     "0");

	constexpr int PERCPU_FD = 1201;
	constexpr int PROG_ARR_FD = 1202;
	constexpr int OUT_ARR_FD = 1203;
	constexpr int STEP_FD = 1204;
	constexpr int STOP_FD = 1205;

	REQUIRE(bpftime_maps_create(
			PERCPU_FD, "scratch",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PERCPU_ARRAY,
					       .key_size = 4,
					       .value_size = 16,
					       .max_ents = 1 }) >= 0);
	REQUIRE(bpftime_maps_create(
			PROG_ARR_FD, "progs",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PROG_ARRAY,
					       .key_size = 4,
					       .value_size = 4,
					       .max_ents = 4 }) >= 0);
	REQUIRE(bpftime_maps_create(
			OUT_ARR_FD, "out",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_ARRAY,
					       .key_size = 4,
					       .value_size = 8,
					       .max_ents = 8 }) >= 0);

	struct bpf_insn stop_insns[] = {
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 10),
		BPF_LDX_MEM(BPF_DW, BPF_REG_6, BPF_REG_0, 0),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_6, -16),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -16),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	struct bpf_insn step_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 10),
		BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_0, 0),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_7, 1),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_7, 0),
		BPF_MOV64_IMM(BPF_REG_3, 2),
		BPF_JMP_IMM(BPF_JGE, BPF_REG_7, 4, 1),
		BPF_MOV64_IMM(BPF_REG_3, 1),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			STEP_FD, (const ebpf_inst *)step_insns,
			sizeof(step_insns) / sizeof(step_insns[0]),
			"step_prog_v1",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	REQUIRE(bpftime_progs_create(
			STOP_FD, (const ebpf_inst *)stop_insns,
			sizeof(stop_insns) / sizeof(stop_insns[0]),
			"stop_prog",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	int k1 = 1, k2 = 2, sfd = STEP_FD, stfd = STOP_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k1, &sfd, 0) == 0);
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k2, &stfd, 0) == 0);

	struct bpf_insn entry_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 7),
		BPF_ST_MEM(BPF_DW, BPF_REG_0, 0, 0),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 1),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog entry((const ebpf_inst *)entry_insns,
			   sizeof(entry_insns) / sizeof(entry_insns[0]),
			   "entry_prog");
	REQUIRE(register_all_helpers(entry) == 0);
	REQUIRE(entry.bpftime_prog_load(false) == 0);

	uint64_t ctx_buf[8] = {};
	uint64_t ret = 99;
	REQUIRE(entry.bpftime_prog_exec(ctx_buf, sizeof(ctx_buf), &ret) == 0);
	REQUIRE(ret == 0);

	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 1);
	const int handed_vcpu = ring->slots[0].vcpu;
	REQUIRE(handed_vcpu >= 0);
	{
		uint32_t zero = 0;
		const auto *base = static_cast<const uint8_t *>(
			bpftime_map_lookup_elem(PERCPU_FD, &zero));
		REQUIRE(base != nullptr);
		uint64_t count_before_drain = 0;
		std::memcpy(&count_before_drain,
			    base + size_t(handed_vcpu) * 16, 8);
		REQUIRE(count_before_drain == 2);
	}
	uint32_t out0 = 0;
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &out0)) == 0);

	software_perf_event_sampler collector;
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &out0)) == 4);
}

TEST_CASE("Async tail_call falls back synchronously when queue is full and survives 8-thread stress",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallStressShm", "*:1", "16", "4096");

	constexpr int PERCPU_FD = 1301;
	constexpr int PROG_ARR_FD = 1302;
	constexpr int OUT_ARR_FD = 1303;
	constexpr int WORKER_FD = 1304;
	constexpr int N_THREADS = 8;
	constexpr int PER_THREAD = 128;

	REQUIRE(bpftime_maps_create(
			PERCPU_FD, "scratch",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PERCPU_ARRAY,
					       .key_size = 4,
					       .value_size = 32,
					       .max_ents = 1 }) >= 0);
	REQUIRE(bpftime_maps_create(
			PROG_ARR_FD, "progs",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PROG_ARRAY,
					       .key_size = 4,
					       .value_size = 4,
					       .max_ents = 2 }) >= 0);
	REQUIRE(bpftime_maps_create(
			OUT_ARR_FD, "out",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_ARRAY,
					       .key_size = 4,
					       .value_size = 8,
					       .max_ents = N_THREADS * PER_THREAD + 32 }) >= 0);

	struct bpf_insn worker_insns[] = {
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 11),
		BPF_LDX_MEM(BPF_DW, BPF_REG_6, BPF_REG_0, 0),
		BPF_LDX_MEM(BPF_W, BPF_REG_7, BPF_REG_0, 8),
		BPF_STX_MEM(BPF_W, BPF_REG_10, BPF_REG_7, -8),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_6, -16),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -8),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -16),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			WORKER_FD, (const ebpf_inst *)worker_insns,
			sizeof(worker_insns) / sizeof(worker_insns[0]),
			"stress_worker",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	int idx0 = 0, wfd = WORKER_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &idx0, &wfd, 0) == 0);

	struct bpf_insn entry_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, PERCPU_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 10),
		BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_6, 0),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_7, 0),
		BPF_LDX_MEM(BPF_W, BPF_REG_7, BPF_REG_6, 8),
		BPF_STX_MEM(BPF_W, BPF_REG_0, BPF_REG_7, 8),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 0),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog entry((const ebpf_inst *)entry_insns,
			   sizeof(entry_insns) / sizeof(entry_insns[0]),
			   "stress_entry");
	REQUIRE(register_all_helpers(entry) == 0);
	REQUIRE(entry.bpftime_prog_load(false) == 0);

	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	software_perf_event_sampler collector;

	for (uint32_t i = 0; i < 24; ++i) {
		struct { uint64_t val; uint32_t idx; uint32_t pad; } c{ 0x9000ULL + i, i, 0 };
		uint64_t ret = 99;
		REQUIRE(entry.bpftime_prog_exec(&c, sizeof(c), &ret) == 0);
	}
	REQUIRE(ring->enqueued.load() == 16);
	REQUIRE(ring->sync_fallbacks.load() == 8);
	REQUIRE(collector.drain_async_tail_calls() == 16);
	for (uint32_t i = 0; i < 24; ++i) {
		REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem(OUT_ARR_FD, &i)) ==
			0x9000ULL + i);
	}

	std::atomic<bool> done{ false };
	std::thread consumer([&] {
		while (!done.load(std::memory_order_acquire))
			(void)collector.drain_async_tail_calls();
		while (collector.drain_async_tail_calls() > 0) {}
	});
	std::vector<std::thread> workers;
	for (int t = 0; t < N_THREADS; ++t) {
		workers.emplace_back([&, t] {
			for (int i = 0; i < PER_THREAD; ++i) {
				const uint32_t id = 24 + t * PER_THREAD + i;
				const uint64_t magic =
					(uint64_t(t + 1) << 32) | uint64_t(i + 0x100);
				struct { uint64_t val; uint32_t idx; uint32_t pad; } c{ magic, id, 0 };
				uint64_t ret = 0;
				REQUIRE(entry.bpftime_prog_exec(&c, sizeof(c), &ret) == 0);
			}
		});
	}
	for (auto &th : workers)
		th.join();
	done.store(true, std::memory_order_release);
	consumer.join();

	for (int t = 0; t < N_THREADS; ++t) {
		for (int i = 0; i < PER_THREAD; ++i) {
			const uint32_t id = 24 + t * PER_THREAD + i;
			const uint64_t magic =
				(uint64_t(t + 1) << 32) | uint64_t(i + 0x100);
			REQUIRE(*static_cast<const uint64_t *>(
					bpftime_map_lookup_elem(OUT_ARR_FD, &id)) ==
				magic);
		}
	}
	auto *vlocks = shm_holder.global_shared_memory.get_vcpu_locks();
	for (uint32_t i = 0; i < vlocks->ncpu; ++i)
		REQUIRE(vlocks->async_in_flight[i].v.load() == 0);
}

TEST_CASE("Async tail_call snapshots live C stack and keeps mutating helpers synchronous",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallStackShm", "*:1", "16", "4096");

	constexpr int PROG_ARR_FD = 1401;
	constexpr int OUT_ARR_FD = 1402;
	constexpr int STACK_READER_FD = 1403;
	constexpr int MUTATING_FD = 1404;

	REQUIRE(bpftime_maps_create(
			PROG_ARR_FD, "progs",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_PROG_ARRAY,
					       .key_size = 4,
					       .value_size = 4,
					       .max_ents = 4 }) >= 0);
	REQUIRE(bpftime_maps_create(
			OUT_ARR_FD, "out",
			bpftime::bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
						       BPF_MAP_TYPE_ARRAY,
					       .key_size = 4,
					       .value_size = 8,
					       .max_ents = 4 }) >= 0);

#if defined(__x86_64__)
	constexpr int SP_OFF = 19 * 8;
#else
	constexpr int SP_OFF = 31 * 8;
#endif
	struct bpf_insn reader_insns[] = {
		BPF_LDX_MEM(BPF_DW, BPF_REG_3, BPF_REG_1, SP_OFF),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_1, -8),
		BPF_MOV64_IMM(BPF_REG_2, 8),
		BPF_EMIT_CALL(112),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -8),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			STACK_READER_FD, (const ebpf_inst *)reader_insns,
			sizeof(reader_insns) / sizeof(reader_insns[0]),
			"stack_reader",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);

	struct bpf_insn mutating_insns[] = {
		BPF_LDX_MEM(BPF_DW, BPF_REG_1, BPF_REG_1, 0),
		BPF_ST_MEM(BPF_DW, BPF_REG_10, -8, 0x4242),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -8),
		BPF_MOV64_IMM(BPF_REG_3, 8),
		BPF_EMIT_CALL(36),
		BPF_MOV64_IMM(BPF_REG_0, 77),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			MUTATING_FD, (const ebpf_inst *)mutating_insns,
			sizeof(mutating_insns) / sizeof(mutating_insns[0]),
			"mutating_prog",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);

	int k0 = 0, k1 = 1, rfd = STACK_READER_FD, mfd = MUTATING_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k0, &rfd, 0) == 0);
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k1, &mfd, 0) == 0);

	struct bpf_insn call0[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 0),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog p0((const ebpf_inst *)call0, sizeof(call0) / sizeof(call0[0]),
			"call_stack_reader");
	REQUIRE(register_all_helpers(p0) == 0);
	REQUIRE(p0.bpftime_prog_load(false) == 0);

	volatile uint64_t stack_sentinel = 0xfeedfacecafebeefULL;
	alignas(8) uint8_t regs[272]{};
	uint64_t sp_val = reinterpret_cast<uintptr_t>(&stack_sentinel);
	std::memcpy(regs + SP_OFF, &sp_val, 8);

	uint64_t ret = 0;
	REQUIRE(p0.bpftime_prog_exec(regs, sizeof(regs), &ret) == 0);
	stack_sentinel = 0x1111111111111111ULL;

	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 1);
	software_perf_event_sampler collector;
	REQUIRE(collector.drain_async_tail_calls() == 1);
	uint32_t out0 = 0;
	REQUIRE(*static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(OUT_ARR_FD, &out0)) ==
		0xfeedfacecafebeefULL);

	struct bpf_insn call1[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 1),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog p1((const ebpf_inst *)call1, sizeof(call1) / sizeof(call1[0]),
			"call_mutating");
	REQUIRE(register_all_helpers(p1) == 0);
	REQUIRE(p1.bpftime_prog_load(false) == 0);

	uint64_t target_var = 0;
	uint64_t ptr_ctx[2] = { reinterpret_cast<uintptr_t>(&target_var), 0 };
	REQUIRE(p1.bpftime_prog_exec(ptr_ctx, sizeof(ptr_ctx), &ret) == 0);
	REQUIRE(ret == 77);
	REQUIRE(target_var == 0x4242);
	REQUIRE(ring->enqueued.load() == 1);

	// Verify perf_output CPU stays within real_ncpu even on overflow vCPU slots.
	{
		const int real_ncpu = bpftime_possible_cpus();
		scoped_async_vcpu_override ov_guard(real_ncpu + 3);
		const int out_cpu = bpftime_get_perf_output_cpu();
		REQUIRE(out_cpu >= 0);
		REQUIRE(out_cpu < real_ncpu);
	}
}

#endif
