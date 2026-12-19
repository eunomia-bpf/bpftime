/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
// Regression test for #704: bpftime_prog_load must reject programs calling
// helpers that were never registered into the VM, instead of succeeding at
// load time and failing on every invocation at runtime.
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <string>
#include <vector>

using namespace bpftime;

namespace
{
// Walk a vector of instructions calling `emit` for each 0x85 (helper call)
// instruction. Kept local so the test does not depend on internal headers.
static std::vector<uint32_t>
collect_helper_calls(const std::vector<struct ebpf_inst> &insns)
{
	std::vector<uint32_t> helpers;
	for (size_t i = 0; i < insns.size(); ++i) {
		const auto &inst = insns[i];
		if (inst.code == 0x18) {
			// Second half of a LDDW is data, skip it.
			++i;
			continue;
		}
		if (inst.code == 0x85 && inst.src_reg == 0)
			helpers.push_back(static_cast<uint32_t>(inst.imm));
	}
	return helpers;
}
} // namespace

TEST_CASE("Reject programs calling unregistered helpers at load time",
	  "[helper][load]")
{
	// r0 = 0
	struct ebpf_inst mov_r0 = { .code = 0xb7, .dst_reg = 0,
				    .src_reg = 0, .off = 0, .imm = 0 };
	// BPF_FUNC_send_signal (109) is not part of any helper group shipped
	// with bpftime (DECISIONS.md forbids sending signals), so the VM never
	// registers its implementation for calls.
	struct ebpf_inst call_109 = { .code = 0x85, .dst_reg = 0,
				      .src_reg = 0, .off = 0,
				      .imm = 109 };
	struct ebpf_inst exit_insn = { .code = 0x95, .dst_reg = 0,
				       .src_reg = 0, .off = 0, .imm = 0 };

	SECTION("Unregistered helper must fail load") {
		bpftime::runtime_config config;
		config.set_vm_name("llvm");
		std::vector<struct ebpf_inst> insns = { mov_r0, call_109,
							exit_insn };
		bpftime_prog prog(insns.data(), insns.size(), "t_unreg_helper",
				  std::move(config));
		REQUIRE(collect_helper_calls(insns) ==
			std::vector<uint32_t>{ 109 });
		REQUIRE(prog.bpftime_prog_load(false) < 0);
	}

	SECTION("Registered helper must still load") {
		bpftime::runtime_config config;
		config.set_vm_name("llvm");
		// BPF_FUNC_get_prandom_u32 (7) is registered by
		// bpftime_helper_group::get_kernel_utils_helper_group().
		struct ebpf_inst call_7 = { .code = 0x85, .dst_reg = 0,
					    .src_reg = 0, .off = 0,
					    .imm = 7 };
		std::vector<struct ebpf_inst> insns = { mov_r0, call_7,
							exit_insn };
		bpftime_prog prog(insns.data(), insns.size(), "t_reg_helper",
				  std::move(config));
		REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
				.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(collect_helper_calls(insns) ==
			std::vector<uint32_t>{ 7 });
		REQUIRE(prog.bpftime_prog_load(false) == 0);
	}

	SECTION("bpf_probe_read_kernel_str (115) loads and copies a string") {
		// libbpf's BPF_CORE_READ_STR_INTO and many tools call 115; it
		// shares bpf_probe_read_str with 45 and 114 (#1244).
		static const char src[] = "text";
		static char dst[8];
		auto lo = [](const void *p) {
			return (int32_t)(uint32_t)(uintptr_t)p;
		};
		auto hi = [](const void *p) {
			return (int32_t)(uint32_t)((uintptr_t)p >> 32);
		};
		std::vector<struct ebpf_inst> insns = {
			{ .code = 0x18, .dst_reg = 1, .imm = lo(dst) },
			{ .imm = hi(dst) },
			{ .code = 0xb7,
			  .dst_reg = 2,
			  .imm = (int32_t)sizeof(dst) },
			{ .code = 0x18, .dst_reg = 3, .imm = lo(src) },
			{ .imm = hi(src) },
			{ .code = 0x85, .imm = 115 },
			exit_insn,
		};
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime_prog prog(insns.data(), insns.size(), "t_read_kstr",
				  std::move(config));
		REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
				.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(prog.bpftime_prog_load(false) == 0);
		uint64_t ret = 0, ctx = 0;
		REQUIRE(prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret) == 0);
		REQUIRE(ret == sizeof(src));
		REQUIRE(std::string(dst) == src);
	}

#ifdef CLOCK_TAI
	SECTION("bpf_ktime_get_tai_ns (208) loads and reads CLOCK_TAI") {
		const ebpf_inst insns[] = {
			{ .code = 0x85, .imm = 208 },
			exit_insn,
		};
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime_prog prog(insns, 2, "t_ktime_tai", std::move(config));
		REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
				.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(prog.bpftime_prog_load(false) == 0);
		auto tai_ns = [] {
			timespec ts{};
			REQUIRE(clock_gettime(CLOCK_TAI, &ts) == 0);
			return (uint64_t)ts.tv_sec * 1000000000ULL +
			       (uint64_t)ts.tv_nsec;
		};
		uint64_t ret = 0;
		// The first exec may compile the program (LLVM), which does not
		// keep errno; warm it so the errno check covers the helper only.
		REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &ret) == 0);
		const uint64_t before = tai_ns();
		errno = EDOM;
		REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &ret) == 0);
		REQUIRE(errno == EDOM);
		const uint64_t after = tai_ns();
		REQUIRE(before <= ret);
		REQUIRE(ret <= after);
	}
#endif
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	SECTION("CUDA program calling device-side helper must still load") {
		// GPU programs (cuda__*) get their helpers (e.g. 503 =
		// bpf_get_block_idx) from the device trampoline, never from
		// this VM; the host-side audit must not reject them.
		bpftime::runtime_config config;
		config.set_vm_name("llvm");
		struct ebpf_inst call_503 = { .code = 0x85, .dst_reg = 0,
					      .src_reg = 0, .off = 0,
					      .imm = 503 };
		std::vector<struct ebpf_inst> insns = { mov_r0, call_503,
							exit_insn };
		bpftime_prog prog(insns.data(), insns.size(),
				  "t_cuda__unreg_helper", std::move(config));
		REQUIRE(collect_helper_calls(insns) ==
			std::vector<uint32_t>{ 503 });
		REQUIRE(prog.bpftime_prog_load(false) == 0);
	}
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	SECTION("ROCm program calling device-side helper must still load") {
		// Helper 506 is supplied by ROCm device bitcode. Neither the
		// host helper audit nor the host JIT should try to resolve it.
		for (bool jit : { false, true }) {
			CAPTURE(jit);
			bpftime::runtime_config config;
			config.set_vm_name("llvm");
			struct ebpf_inst call_506 = { .code = 0x85,
						     .dst_reg = 0,
						     .src_reg = 0,
						     .off = 0, .imm = 506 };
			std::vector<struct ebpf_inst> insns = {
				mov_r0, call_506, exit_insn
			};
			bpftime_prog prog(insns.data(), insns.size(),
					  "t_helper__rocm", std::move(config));
			REQUIRE(prog.is_rocm());
			REQUIRE(prog.bpftime_prog_load(jit) == 0);
			REQUIRE(prog.prepare_for_signal_execution() == -ENOTSUP);
			uint64_t result = 0;
			REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &result) ==
				-EINVAL);
		}
	}
#endif
}

#if defined(__linux__) && defined(__x86_64__)
#include <cerrno>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

TEST_CASE("NUMA helper loads and follows the running CPU", "[helper][numa]")
{
	cpu_set_t allowed;
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	struct restore_affinity {
		cpu_set_t mask;
		~restore_affinity() { sched_setaffinity(0, sizeof(mask), &mask); }
	} restore{allowed};

	const ebpf_inst insns[] = {
		{ EBPF_OP_CALL, 0, 0, 0, 42 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	for (bool jit : {false, true}) {
		runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime_prog prog(insns, 2, "numa_node", std::move(config));
		REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
				.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(prog.bpftime_prog_load(jit) == 0);
		// The LLVM backend compiles lazily on the first exec, and that
		// first compile in a process does not preserve errno (it ends
		// at ESPIPE). Warm the compile before the checked loop so the
		// errno assertion below covers the helper path, not LLVM's
		// one-time setup.
		{
			const int outer_errno = errno;
			uint64_t warm = 0;
			REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &warm) == 0);
			errno = outer_errno;
		}
		for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
			if (!CPU_ISSET(cpu, &allowed)) continue;
			cpu_set_t pinned;
			CPU_ZERO(&pinned);
			CPU_SET(cpu, &pinned);
			REQUIRE(sched_setaffinity(0, sizeof(pinned), &pinned) == 0);
			unsigned expected = 0;
			REQUIRE(syscall(SYS_getcpu, nullptr, &expected, nullptr) == 0);
			uint64_t result = UINT64_MAX;
			errno = EDOM;
			REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &result) == 0);
			REQUIRE(errno == EDOM);
			REQUIRE(result == expected);
		}
	}
}
#endif
