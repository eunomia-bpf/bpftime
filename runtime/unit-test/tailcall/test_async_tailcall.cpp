/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

#include "base_attach_impl.hpp"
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
#include <csignal>
#include <string>
#include <sys/wait.h>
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
	const int32_t v0 = ring->slots[0].vcpu.load();
	const int32_t v1 = ring->slots[1].vcpu.load();
	REQUIRE(v0 >= 0);
	REQUIRE(v1 >= 0);
	REQUIRE(v0 != v1);
	if (real_cpus >= 2) {
		// Real CPU slots must be leased before spilling to overflow.
		REQUIRE(v0 < real_cpus);
		REQUIRE(v1 < real_cpus);
	}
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

	REQUIRE(ring->async_in_flight[v0].tag.load() == 0);
	REQUIRE(ring->async_in_flight[v1].tag.load() == 0);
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
		REQUIRE(ring->async_in_flight[i].tag.load() == 0);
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

TEST_CASE("Async tail_call enforces transitive eligibility, depth budget, and oversized ctx fallback",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallSafetyShm", "*:1", "16", "0");

	constexpr int PROG_ARR_FD = 1501;
	constexpr int OUT_ARR_FD = 1502;
	constexpr int HOP_FD = 1503;
	constexpr int MUTATING_FD = 1504;
	constexpr int SIGNAL_FD = 1505;
	constexpr int DEPTH_FD = 1506;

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

	// Slot 0: hop program that tail-calls slot 1 (mutating) -> chained tail-call.
	struct bpf_insn hop_insns[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 1),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			HOP_FD, (const ebpf_inst *)hop_insns,
			sizeof(hop_insns) / sizeof(hop_insns[0]), "hop_prog",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);

	// Slot 1: mutating program using bpf_probe_write_user(36).
	struct bpf_insn mut_insns[] = {
		BPF_LDX_MEM(BPF_DW, BPF_REG_1, BPF_REG_1, 0),
		BPF_ST_MEM(BPF_DW, BPF_REG_10, -8, 0x55aa),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -8),
		BPF_MOV64_IMM(BPF_REG_3, 8),
		BPF_EMIT_CALL(36),
		BPF_MOV64_IMM(BPF_REG_0, 55),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			MUTATING_FD, (const ebpf_inst *)mut_insns,
			sizeof(mut_insns) / sizeof(mut_insns[0]), "mut_prog",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);

	// Audit rejects bpf_send_signal(109), bpf_send_signal_thread(117),
	// bpf_get_current_uid_gid(15), and bpf_get_current_cgroup_id(80).
	for (int32_t bad_helper : { 15, 27, 36, 58, 67, 80, 109, 117, 125, 187 }) {
		struct bpf_insn bad[] = {
			BPF_MOV64_IMM(BPF_REG_1, 0),
			BPF_EMIT_CALL(bad_helper),
			BPF_MOV64_IMM(BPF_REG_0, 0),
			BPF_EXIT_INSN(),
		};
		bool tc = false;
		REQUIRE_FALSE(bpftime_audit_async_tail_call_insns(
			(const ebpf_inst *)bad, sizeof(bad) / sizeof(bad[0]), tc));
	}

	int k0 = 0, k1 = 1, hfd = HOP_FD, mfd = MUTATING_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k0, &hfd, 0) == 0);
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k1, &mfd, 0) == 0);

	// Entry tail-calls hop_prog (slot 0), which chains to mut_prog (slot 1).
	// Transitive PROG_ARRAY audit must keep the chain synchronous so
	// bpf_probe_write_user succeeds in the target.
	struct bpf_insn entry0[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 0),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog p0((const ebpf_inst *)entry0, sizeof(entry0) / sizeof(entry0[0]),
			"chained_entry");
	REQUIRE(register_all_helpers(p0) == 0);
	REQUIRE(p0.bpftime_prog_load(false) == 0);

	uint64_t target_val = 0;
	uint64_t ptr_ctx[2] = { reinterpret_cast<uintptr_t>(&target_val), 0 };
	uint64_t ret = 0;
	REQUIRE(p0.bpftime_prog_exec(ptr_ctx, sizeof(ptr_ctx), &ret) == 0);
	REQUIRE(ret == 55);
	REQUIRE(target_val == 0x55aa);
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 0);

	// Now remove mutating prog and install a self-recursive counter in slot 2
	// to verify tail_call_depth budget is preserved across offload AND oversized
	// contexts (> MAX_CTX_BYTES) fall back synchronously.
	REQUIRE(bpftime_map_delete_elem(PROG_ARR_FD, &k0) == 0);
	REQUIRE(bpftime_map_delete_elem(PROG_ARR_FD, &k1) == 0);

	// Self-recursive prog: increment OUT_ARR[0], then tail-call slot 2 again.
	struct bpf_insn depth_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -4, 0),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_EMIT_CALL(1),
		BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 7),
		BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_0, 0),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_7, 1),
		BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_7, 0),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 2),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			DEPTH_FD, (const ebpf_inst *)depth_insns,
			sizeof(depth_insns) / sizeof(depth_insns[0]),
			"depth_prog",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	int k2 = 2, dfd = DEPTH_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k2, &dfd, 0) == 0);

	struct bpf_insn call2[] = {
		BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
		BPF_MOV64_IMM(BPF_REG_3, 2),
		BPF_EMIT_CALL(12),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	bpftime_prog p2((const ebpf_inst *)call2, sizeof(call2) / sizeof(call2[0]),
			"call_depth");
	REQUIRE(register_all_helpers(p2) == 0);
	REQUIRE(p2.bpftime_prog_load(false) == 0);

	// Oversized context (> 320B) must stay synchronous (enqueued remains 0).
	uint32_t out0 = 0;
	uint64_t zero = 0;
	REQUIRE(bpftime_map_update_elem(OUT_ARR_FD, &out0, &zero, 0) == 0);
	std::vector<uint8_t> big_ctx(bpftime_async_tail_call_ring::MAX_CTX_BYTES + 64, 0);
	REQUIRE(p2.bpftime_prog_exec(big_ctx.data(), big_ctx.size(), &ret) == 0);
	REQUIRE(ring->enqueued.load() == 0);
	REQUIRE(*static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(OUT_ARR_FD, &out0)) == 32);

	// Starting at depth 29: target runs hop 30 (offload), collector starts at
	// depth 30 and must stop at MAX_TAIL_CALL_CNT=32 -> exactly 3 invocations
	// (depths 30, 31, 32), not 32+!
	REQUIRE(bpftime_map_update_elem(OUT_ARR_FD, &out0, &zero, 0) == 0);
	uint8_t small_ctx[64]{};
	{
		scoped_async_tail_call_depth depth_start(29);
		REQUIRE(p2.bpftime_prog_exec(small_ctx, sizeof(small_ctx), &ret) == 0);
	}
	REQUIRE(ring->enqueued.load() == 1);
	software_perf_event_sampler collector;
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(OUT_ARR_FD, &out0)) == 3);
	(void)SIGNAL_FD;
}

TEST_CASE("Async tail_call cross-process fork, stack snapshot, and crash recovery",
	  "[tailcall][async_tailcall]")
{
	scoped_async_shm shm("AsyncTailCallForkShm", "*:1", "16", "4096");

	constexpr int PROG_ARR_FD = 1601;
	constexpr int OUT_ARR_FD = 1602;
	constexpr int WORKER_FD = 1603;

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

#if defined(__x86_64__)
	constexpr int SP_OFF = 19 * 8;
#else
	constexpr int SP_OFF = 31 * 8;
#endif
	// Worker records:
	//   out[0] = value read from child's live C stack via bpf_probe_read_user
	//   out[1] = bpf_get_current_pid_tgid() (must match child pid/tid)
	//   out[2] = bpf_ktime_get_ns() (must be <= drain timestamp)
	//   out[3] = bpf_get_attach_cookie() (must match child cookie)
	//   out[4] = bpf_get_func_ip() (must match child func_ip)
	//   out[5] = first 8 bytes of bpf_get_current_comm() (non-zero)
	struct bpf_insn worker_insns[] = {
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1),
		// out[0]: probe_read_user(&val, 8, sp)
		BPF_LDX_MEM(BPF_DW, BPF_REG_3, BPF_REG_6, SP_OFF),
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
		// out[1]: pid_tgid
		BPF_EMIT_CALL(14),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_0, -8),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 1),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -8),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		// out[2]: ktime_get_ns
		BPF_EMIT_CALL(5),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_0, -8),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 2),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -8),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		// out[3]: attach_cookie
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_EMIT_CALL(174),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_0, -8),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 3),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -8),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		// out[4]: func_ip
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_EMIT_CALL(173),
		BPF_STX_MEM(BPF_DW, BPF_REG_10, BPF_REG_0, -8),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 4),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -8),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		// out[5]: comm[0..7]
		BPF_ST_MEM(BPF_DW, BPF_REG_10, -24, 0),
		BPF_ST_MEM(BPF_DW, BPF_REG_10, -16, 0),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_1, -24),
		BPF_MOV64_IMM(BPF_REG_2, 16),
		BPF_EMIT_CALL(16),
		BPF_ST_MEM(BPF_W, BPF_REG_10, -12, 5),
		BPF_LD_IMM64_RAW_FULL(BPF_REG_1, 0, 0, 0, OUT_ARR_FD, 0),
		BPF_MOV64_REG(BPF_REG_2, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -12),
		BPF_MOV64_REG(BPF_REG_3, BPF_REG_10),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_3, -24),
		BPF_MOV64_IMM(BPF_REG_4, 0),
		BPF_EMIT_CALL(2),
		BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
	REQUIRE(bpftime_progs_create(
			WORKER_FD, (const ebpf_inst *)worker_insns,
			sizeof(worker_insns) / sizeof(worker_insns[0]),
			"fork_worker",
			(int)bpftime::bpf_prog_type::BPF_PROG_TYPE_KPROBE) >= 0);
	int k0 = 0, wfd = WORKER_FD;
	REQUIRE(bpftime_map_update_elem(PROG_ARR_FD, &k0, &wfd, 0) == 0);

	// 1) Real cross-process producer (fork + SHM_OPEN_ONLY): snapshot live
	//    child stack + forward pid/tid, ktime, cookie, func_ip, comm.
	const uint64_t before_fork_ns =
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch())
			.count();
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		struct bpf_insn entry_insns[] = {
			BPF_LD_IMM64_RAW_FULL(BPF_REG_2, 0, 0, 0, PROG_ARR_FD, 0),
			BPF_MOV64_IMM(BPF_REG_3, 0),
			BPF_EMIT_CALL(12),
			BPF_MOV64_IMM(BPF_REG_0, 0),
			BPF_EXIT_INSN(),
		};
		bpftime_prog entry((const ebpf_inst *)entry_insns,
				   sizeof(entry_insns) / sizeof(entry_insns[0]),
				   "fork_entry");
		if (register_all_helpers(entry) != 0 ||
		    entry.bpftime_prog_load(false) != 0)
			_exit(2);
		volatile uint64_t child_sentinel = 0xcafebabe12345678ULL;
		alignas(8) uint8_t regs[272]{};
		uint64_t sp_val = reinterpret_cast<uintptr_t>(&child_sentinel);
		std::memcpy(regs + SP_OFF, &sp_val, 8);
		current_thread_bpf_cookie = 424242ULL;
		attach::current_thread_attach_func_ip = 0x1020304050ULL;
		uint64_t ret = 0;
		int rc = entry.bpftime_prog_exec(regs, sizeof(regs), &ret);
		child_sentinel = 0xdead0000dead0000ULL;
		_exit(rc == 0 ? 0 : 3);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	const uint64_t after_child_ns =
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch())
			.count();

	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 1);
	software_perf_event_sampler collector;
	REQUIRE(collector.drain_async_tail_calls() == 1);

	auto read_out = [&](uint32_t idx) -> uint64_t {
		return *static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(OUT_ARR_FD, &idx));
	};
	REQUIRE(read_out(0) == 0xcafebabe12345678ULL);
	REQUIRE((read_out(1) >> 32) == static_cast<uint64_t>(child));
	REQUIRE((read_out(1) & 0xffffffffULL) == static_cast<uint64_t>(child));
	REQUIRE(read_out(2) >= before_fork_ns);
	REQUIRE(read_out(2) <= after_child_ns);
	REQUIRE(read_out(3) == 424242ULL);
	REQUIRE(read_out(4) == 0x1020304050ULL);
	REQUIRE(read_out(5) != 0);

	// 2) Dead producer process (SIGKILL after try_reserve + pinning vcpu)
	//    must be reclaimed without leaking async_in_flight.
	pid_t dead_prod = fork();
	REQUIRE(dead_prod >= 0);
	if (dead_prod == 0) {
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *r = shm_holder.global_shared_memory
				  .get_async_tail_call_ring();
		const int pid = getpid();
		const int tid = static_cast<int>(syscall(SYS_gettid));
		const uint64_t p = r->try_reserve(pid, tid);
		if (p == bpftime_async_tail_call_ring::INVALID_POS)
			_exit(4);
		auto &s = r->slots[p & r->mask];
		s.vcpu.store(0, std::memory_order_release);
		r->mark_vcpu_in_flight(0, p);
		kill(pid, SIGKILL);
		_exit(5);
	}
	REQUIRE(waitpid(dead_prod, &status, 0) == dead_prod);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(ring->async_in_flight[0].tag.load() != 0);
	REQUIRE(collector.drain_async_tail_calls() == 0);
	REQUIRE(ring->dead_skipped.load() == 1);
	REQUIRE(ring->async_in_flight[0].tag.load() == 0);

	// 3) Single dead thread inside a LIVE process must be reclaimed via
	//    tgkill(pid, tid, 0) == ESRCH without stalling cons_pos.
	std::thread doomed([&] {
		const int pid = getpid();
		const int tid = static_cast<int>(syscall(SYS_gettid));
		const uint64_t p = ring->try_reserve(pid, tid);
		REQUIRE(p != bpftime_async_tail_call_ring::INVALID_POS);
		auto &s = ring->slots[p & ring->mask];
		s.vcpu.store(0, std::memory_order_release);
		ring->mark_vcpu_in_flight(0, p);
		// Exit thread without committing while process remains alive.
	});
	doomed.join();
	REQUIRE(ring->async_in_flight[0].tag.load() != 0);
	// pthread_join() can return on CLONE_CHILD_CLEARTID microseconds before
	// Linux finishes release_task() and tgkill() observes ESRCH.
	for (int attempt = 0;
	     attempt < 100 && ring->dead_skipped.load() < 2; ++attempt) {
		REQUIRE(collector.drain_async_tail_calls() == 0);
		if (ring->dead_skipped.load() < 2)
			usleep(1000);
	}
	REQUIRE(ring->dead_skipped.load() == 2);
	REQUIRE(ring->async_in_flight[0].tag.load() == 0);

	// 4) Dead collector (SIGKILL while holding consumer_lock mid-continuation)
	//    must recover EOWNERDEAD, unpin active_vcpu, and skip the crashed slot.
	const uint64_t pos_crash = ring->try_reserve(
		getpid(), static_cast<int>(syscall(SYS_gettid)));
	REQUIRE(pos_crash != bpftime_async_tail_call_ring::INVALID_POS);
	auto &sc = ring->slots[pos_crash & ring->mask];
	sc.target_prog_fd = WORKER_FD;
	sc.ctx_len = 0;
	sc.vcpu.store(0, std::memory_order_release);
	ring->mark_vcpu_in_flight(0, pos_crash);
	REQUIRE(ring->commit(pos_crash));

	pid_t dead_col = fork();
	REQUIRE(dead_col >= 0);
	if (dead_col == 0) {
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *r = shm_holder.global_shared_memory
				  .get_async_tail_call_ring();
		if (!r->consumer_lock.try_lock())
			_exit(6);
		r->active_vcpu.store(0, std::memory_order_relaxed);
		r->active_pos.store(pos_crash, std::memory_order_release);
		kill(getpid(), SIGKILL);
		_exit(7);
	}
	REQUIRE(waitpid(dead_col, &status, 0) == dead_col);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(collector.drain_async_tail_calls() == 0);
	REQUIRE(ring->dead_skipped.load() == 3);
	REQUIRE(ring->async_in_flight[0].tag.load() == 0);
	REQUIRE(ring->cons_pos.load() == pos_crash + 1);
}

#endif
