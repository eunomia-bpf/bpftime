/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <catch2/catch_test_macros.hpp>
#include "bpf_attach_ctx.hpp"
#include "bpftime_config.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "perf_event_sampler.hpp"
#include "platform_utils.hpp"
#include <atomic>
#include <boost/interprocess/shared_memory_object.hpp>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

using namespace bpftime;

namespace
{
static ebpf_inst insn(uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i)
{
	return ebpf_inst{ c, d, s, o, i };
}

struct env_guard {
	std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
	void set(const char *k, const char *v)
	{
		const char *old = std::getenv(k);
		saved.push_back({ k, { old != nullptr, old ? old : "" } });
		if (v)
			::setenv(k, v, 1);
		else
			::unsetenv(k);
	}
	~env_guard()
	{
		for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
			if (it->second.first)
				::setenv(it->first.c_str(),
					 it->second.second.c_str(), 1);
			else
				::unsetenv(it->first.c_str());
		}
	}
};

struct shm_fixture {
	env_guard env;
	std::string name;
	shm_fixture(const char *rules, const char *qsize = "16",
		    const char *ssize = "4096")
	{
		static std::atomic<uint32_t> seq{ 0 };
		name = "AsyncTcTest-" + std::to_string(::getpid()) + "-" +
		       std::to_string(seq.fetch_add(1));
		env.set("BPFTIME_GLOBAL_SHM_NAME", name.c_str());
		env.set("BPFTIME_ASYNC_EXEC", rules);
		env.set("BPFTIME_ASYNC_EXEC_QUEUE_SIZE", qsize);
		env.set("BPFTIME_ASYNC_EXEC_STACK_SIZE", ssize);
		bpftime_destroy_global_shm();
		boost::interprocess::shared_memory_object::remove(name.c_str());
		bpftime_initialize_global_shm(
			shm_open_type::SHM_REMOVE_AND_CREATE);
		runtime_config cfg = construct_runtime_config_from_env();
		cfg.set_vm_name(DEFAULT_VM_NAME);
		shm_holder.global_shared_memory.set_runtime_config(
			std::move(cfg));
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		boost::interprocess::shared_memory_object::remove(name.c_str());
	}
};

static int make_map(bpf_map_type t, uint32_t ks, uint32_t vs, uint32_t me,
		    const char *nm)
{
	return bpftime_maps_create(
		-1, nm,
		bpf_map_attr{ .type = (int)t,
			      .key_size = ks,
			      .value_size = vs,
			      .max_ents = me });
}

// Writes *(uint64_t*)ctx into PERCPU_ARRAY[0] (offset 0) and tail-calls pa[idx].
static std::vector<ebpf_inst> mk_stage0_prog(int percpu_fd, int pa_fd,
					     int32_t pa_idx)
{
	return {
		insn(0xbf, 6, 1, 0, 0), // r6 = ctx
		insn(0x79, 7, 6, 0, 0), // r7 = *(u64*)ctx
		insn(0x62, 10, 0, -4, 0), // key = 0
		insn(0x18, 1, 1, 0, percpu_fd), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1), // map_lookup_elem
		insn(0x15, 0, 0, 1, 0),
		insn(0x7b, 0, 7, 0, 0), // *val = r7
		insn(0xbf, 1, 6, 0, 0),
		insn(0x18, 2, 1, 0, pa_fd), insn(0, 0, 0, 0, 0),
		insn(0xb7, 3, 0, 0, pa_idx),
		insn(0x85, 0, 0, 0, 12), // bpf_tail_call
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
}

// Reads PERCPU_ARRAY[0], atomically adds it to ARRAY[0], and records ktime/comm
// /func_ip/cookie into ARRAY[1..4] if extra_fd >= 0.
static std::vector<ebpf_inst> mk_stage1_prog(int percpu_fd, int out_fd)
{
	return {
		insn(0x62, 10, 0, -4, 0),
		insn(0x18, 1, 1, 0, percpu_fd), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1), // lookup percpu[0]
		insn(0x15, 0, 0, 9, 0),
		insn(0x79, 7, 0, 0, 0), // r7 = percpu val
		insn(0x62, 10, 0, -4, 0),
		insn(0x18, 1, 1, 0, out_fd), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1), // lookup out[0]
		insn(0x15, 0, 0, 1, 0),
		insn(0xdb, 0, 7, 0, 0), // atomic add *out += r7
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
}

// Non-tail-call program that increments PERCPU_ARRAY[0] by 1.
static std::vector<ebpf_inst> mk_percpu_inc_prog(int percpu_fd)
{
	return {
		insn(0x62, 10, 0, -4, 0),
		insn(0x18, 1, 1, 0, percpu_fd), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1),
		insn(0x15, 0, 0, 3, 0),
		insn(0x79, 1, 0, 0, 0),
		insn(0x07, 1, 0, 0, 1),
		insn(0x7b, 0, 1, 0, 0),
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
}

// Reads 8B from ctx->sp (offset 19*8 on x86_64, 31*8 on aarch64) via
// bpf_probe_read(4) and stores into out_fd[0], plus ktime into out_fd[1],
// func_ip into out_fd[2], attach_cookie into out_fd[3].
static std::vector<ebpf_inst> mk_stack_and_meta_prog(int out_fd)
{
#if defined(__x86_64__)
	constexpr int16_t sp_off = 19 * 8;
#else
	constexpr int16_t sp_off = 31 * 8;
#endif
	auto store_out = [&](int32_t key, uint8_t reg) {
		return std::vector<ebpf_inst>{
			insn(0x62, 10, 0, -4, key),
			insn(0x18, 1, 1, 0, out_fd), insn(0, 0, 0, 0, 0),
			insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
			insn(0x85, 0, 0, 0, 1),
			insn(0x15, 0, 0, 1, 0),
			insn(0x7b, 0, reg, 0, 0),
		};
	};
	std::vector<ebpf_inst> p = {
		insn(0x79, 3, 1, sp_off, 0), // r3 = ctx->sp
		insn(0xbf, 1, 10, 0, 0), insn(0x07, 1, 0, 0, -16),
		insn(0xb7, 2, 0, 0, 8),
		insn(0x85, 0, 0, 0, 4), // bpf_probe_read
		insn(0x79, 6, 10, -16, 0), // r6 = *(u64*)stack
	};
	auto s0 = store_out(0, 6);
	p.insert(p.end(), s0.begin(), s0.end());
	p.push_back(insn(0x85, 0, 0, 0, 5)); // ktime_get_ns
	p.push_back(insn(0xbf, 6, 0, 0, 0));
	auto s1 = store_out(1, 6);
	p.insert(p.end(), s1.begin(), s1.end());
	p.push_back(insn(0x85, 0, 0, 0, 173)); // get_func_ip
	p.push_back(insn(0xbf, 6, 0, 0, 0));
	auto s2 = store_out(2, 6);
	p.insert(p.end(), s2.begin(), s2.end());
	p.push_back(insn(0x85, 0, 0, 0, 174)); // get_attach_cookie
	p.push_back(insn(0xbf, 6, 0, 0, 0));
	auto s3 = store_out(3, 6);
	p.insert(p.end(), s3.begin(), s3.end());
	p.push_back(insn(0xb7, 0, 0, 0, 0));
	p.push_back(insn(0x95, 0, 0, 0, 0));
	return p;
}

static void put_pa(int pa_fd, uint32_t idx, int32_t prog_fd)
{
	REQUIRE(bpftime_map_update_elem(pa_fd, &idx, &prog_fd, 0) == 0);
}
} // namespace

TEST_CASE("async tail_call OFF preserves strict 1:1 vCPU layout",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx(nullptr);
	auto &shm = shm_holder.global_shared_memory;
	REQUIRE(shm.get_async_tail_call_ring() == nullptr);
	REQUIRE(shm.vcpu_slot_count() == bpftime_possible_cpus());
}

TEST_CASE("async tail_call rule parsing, nth trigger, and eligibility audit",
	  "[async_tailcall][tailcall]")
{
	bpftime_async_tail_call_ring::rule rs[16];
	REQUIRE(bpftime_async_tail_call_ring::parse_rules(
			"#4:2, unwind*:1, entry_prog, !free_hook", rs, 16) == 4);
	REQUIRE(rs[0].is_index);
	REQUIRE(rs[0].prog_index == 4);
	REQUIRE(rs[0].nth == 2);
	REQUIRE(!rs[0].negate);
	REQUIRE(!rs[1].is_index);
	REQUIRE(std::string(rs[1].pattern) == "unwind*");
	REQUIRE(rs[1].nth == 1);
	REQUIRE(!rs[2].is_index);
	REQUIRE(std::string(rs[2].pattern) == "entry_prog");
	REQUIRE(rs[2].nth == 0);
	REQUIRE(rs[3].negate);
	REQUIRE(std::string(rs[3].pattern) == "free_hook");

	bool calls_tc = false, needs_stack = false;
	std::vector<ebpf_inst> ok = { insn(0x85, 0, 0, 0, 12),
				      insn(0xb7, 0, 0, 0, 0),
				      insn(0x95, 0, 0, 0, 0) };
	REQUIRE(bpftime_audit_async_tail_call_insns(ok.data(), ok.size(),
						    calls_tc, &needs_stack));
	REQUIRE(calls_tc);
	REQUIRE(needs_stack);
	std::vector<ebpf_inst> pure_calc = { insn(0xb7, 0, 0, 0, 42),
					     insn(0x95, 0, 0, 0, 0) };
	REQUIRE(bpftime_audit_async_tail_call_insns(
		pure_calc.data(), pure_calc.size(), calls_tc, &needs_stack));
	REQUIRE_FALSE(calls_tc);
	REQUIRE_FALSE(needs_stack);
	for (int32_t bad_helper :
	     { 15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187 }) {
		std::vector<ebpf_inst> bad = {
			insn(0x85, 0, 0, 0, bad_helper),
			insn(0xb7, 0, 0, 0, 0),
			insn(0x95, 0, 0, 0, 0),
		};
		REQUIRE_FALSE(bpftime_audit_async_tail_call_insns(
			bad.data(), bad.size(), calls_tc));
	}
	std::vector<ebpf_inst> callx = { insn(0x8d, 0, 0, 0, 0),
					 insn(0x95, 0, 0, 0, 0) };
	REQUIRE_FALSE(bpftime_audit_async_tail_call_insns(
		callx.data(), callx.size(), calls_tc));

	// nth=2: hop 1 runs synchronously, hop 2 offloads to collector.
	shm_fixture fx2("*:2");
	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 4, "out");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");
	auto s0i = mk_stage0_prog(pc, pa, 1);
	std::vector<ebpf_inst> h1i = {
		insn(0x18, 2, 1, 0, pa), insn(0, 0, 0, 0, 0),
		insn(0xb7, 3, 0, 0, 2),
		insn(0x85, 0, 0, 0, 12),
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
	auto s2i = mk_stage1_prog(pc, out);
	int fd0 = bpftime_progs_create(-1, s0i.data(), s0i.size(), "s0",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd1 = bpftime_progs_create(-1, h1i.data(), h1i.size(), "h1",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd2 = bpftime_progs_create(-1, s2i.data(), s2i.size(), "s2",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	put_pa(pa, 1, fd1);
	put_pa(pa, 2, fd2);

	software_perf_event_sampler collector;
	auto &ctx = collector.attach_ctx();
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);
	uint64_t arg = 77, ret = 0;
	REQUIRE(ctx.find_instantiated_prog(fd0)->bpftime_prog_exec(
			&arg, sizeof(arg), &ret) == 0);
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring->enqueued.load() == 1);
	uint32_t k0 = 0;
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 77);

	// Transitive PROG_ARRAY invalidation: inserting a denied helper into pa
	// forces synchronous execution on the very next call.
	std::vector<ebpf_inst> denied = { insn(0x85, 0, 0, 0, 36),
					  insn(0xb7, 0, 0, 0, 0),
					  insn(0x95, 0, 0, 0, 0) };
	int fd_bad = bpftime_progs_create(
		-1, denied.data(), denied.size(), "bad",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	put_pa(pa, 5, fd_bad);
	arg = 23;
	REQUIRE(ctx.find_instantiated_prog(fd0)->bpftime_prog_exec(
			&arg, sizeof(arg), &ret) == 0);
	REQUIRE(ring->enqueued.load() == 1); // stayed sync!
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 100);
}

TEST_CASE("async tail_call multithread handoff, stack snapshot, saturation PERCPU sum, and slow collector",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("*:1", "16", "4096");
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring != nullptr);

	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int sync_pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1,
			       "sync_pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "out");
	int meta = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "meta");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");

	auto s0i = mk_stage0_prog(pc, pa, 0);
	auto s1i = mk_stage1_prog(pc, out);
	auto inci = mk_percpu_inc_prog(sync_pc);
	auto metai = mk_stack_and_meta_prog(meta);
	std::vector<ebpf_inst> s0_meta = {
		insn(0x18, 2, 1, 0, pa), insn(0, 0, 0, 0, 0),
		insn(0xb7, 3, 0, 0, 1),
		insn(0x85, 0, 0, 0, 12),
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
	int fd0 = bpftime_progs_create(-1, s0i.data(), s0i.size(), "s0",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd1 = bpftime_progs_create(-1, s1i.data(), s1i.size(), "s1",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd_inc = bpftime_progs_create(
		-1, inci.data(), inci.size(), "inc",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd_m0 = bpftime_progs_create(
		-1, s0_meta.data(), s0_meta.size(), "m0",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd_m1 = bpftime_progs_create(
		-1, metai.data(), metai.size(), "m1",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	put_pa(pa, 0, fd1);
	put_pa(pa, 1, fd_m1);

	software_perf_event_sampler collector;
	auto &ctx = collector.attach_ctx();
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);

	// 1. Stack snapshot + helper forwarding (ktime, func_ip, cookie).
	volatile uint64_t stack_marker = 0x1122334455667788ULL;
	uint8_t regs[256]{};
#if defined(__x86_64__)
	constexpr size_t sp_off = 19 * 8;
#else
	constexpr size_t sp_off = 31 * 8;
#endif
	uint64_t sp_val = reinterpret_cast<uint64_t>(&stack_marker);
	std::memcpy(regs + sp_off, &sp_val, 8);
	attach::current_thread_attach_func_ip = 0xdeadbeefULL;
	uint64_t ret = 0;
	REQUIRE(ctx.find_instantiated_prog(fd_m0)->bpftime_prog_exec(
			regs, sizeof(regs), &ret) == 0);
	attach::current_thread_attach_func_ip = 0;
	REQUIRE(collector.drain_async_tail_calls() == 1);
	uint32_t k0 = 0, k1 = 1, k2 = 2;
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) ==
		0x1122334455667788ULL);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k1) > 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k2) ==
		0xdeadbeefULL);

	// 2. Saturate ALL 16 async slots without draining, then run non-tail-call
	//    PERCPU_ARRAY counter 100 times -> userspace sum MUST equal 100.
	for (int i = 0; i < 16; ++i) {
		uint64_t v = 1;
		REQUIRE(ctx.find_instantiated_prog(fd0)->bpftime_prog_exec(
				&v, sizeof(v), &ret) == 0);
	}
	auto *p_inc = ctx.find_instantiated_prog(fd_inc);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0;
		REQUIRE(p_inc->bpftime_prog_exec(&dummy, sizeof(dummy), &ret) ==
			0);
	}
	const auto *percpu_vals = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(sync_pc, &k0));
	REQUIRE(percpu_vals != nullptr);
	uint64_t sum = 0;
	const int real_ncpu = bpftime_possible_cpus();
	for (int c = 0; c < real_ncpu; ++c)
		sum += percpu_vals[c];
	REQUIRE(sum == 100);

	// 3. Slow collector preserves all 16 queued continuations while
	//    saturated producers fall back synchronously without dropping work.
	*(uint64_t *)bpftime_map_lookup_elem(out, &k0) = 0;
	const uint64_t fb_before = ring->sync_fallbacks.load();
	const uint64_t dead_before = ring->dead_skipped.load();
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	for (int i = 0; i < 5; ++i) {
		uint64_t v = 5;
		REQUIRE(ctx.find_instantiated_prog(fd0)->bpftime_prog_exec(
				&v, sizeof(v), &ret) == 0);
	}
	REQUIRE(ring->sync_fallbacks.load() >= fb_before + 5);
	// All 5 overflow calls ran synchronously; 16 queued slots wait intact.
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 25);
	size_t drained = 0;
	while (size_t d = collector.drain_async_tail_calls())
		drained += d;
	REQUIRE(drained == 16);
	REQUIRE(ring->dead_skipped.load() == dead_before);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 25 + 16);

	// 4. Concurrent stress with live collector draining. Cap worker count
	//    to real_ncpu so saturated fallback never exceeds real vCPU locks.
	*(uint64_t *)bpftime_map_lookup_elem(out, &k0) = 0;
	std::atomic<bool> stop{ false };
	std::thread drainer([&] {
		while (!stop.load(std::memory_order_acquire)) {
			if (collector.drain_async_tail_calls() == 0)
				std::this_thread::yield();
		}
		while (collector.drain_async_tail_calls() > 0) {
		}
	});
	const int n_threads = std::min(8, std::max(1, real_ncpu));
	std::vector<std::thread> workers;
	for (int t = 0; t < n_threads; ++t) {
		workers.emplace_back([&] {
			auto *p0 = ctx.find_instantiated_prog(fd0);
			uint64_t r = 0;
			for (uint64_t i = 1; i <= 50; ++i) {
				uint64_t val = i;
				(void)p0->bpftime_prog_exec(&val, sizeof(val),
							    &r);
			}
		});
	}
	for (auto &w : workers)
		w.join();
	stop.store(true, std::memory_order_release);
	drainer.join();
	// n_threads * sum(1..50 = 1275), exact across async + sync fallback.
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) ==
		static_cast<uint64_t>(n_threads) * 1275ULL);
}

TEST_CASE("async tail_call keeps unmatched tail-call PERCPU_ARRAY visible to userspace",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("stage1:1", "16", "4096");
	int pc_unmatched = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4,
				    8, 1, "pc_unm");
	int pa_unmatched = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4,
				    4, "pa_unm");
	std::vector<ebpf_inst> s0 = {
		insn(0xbf, 6, 1, 0, 0),
		insn(0x62, 10, 0, -4, 0),
		insn(0x18, 1, 1, 0, pc_unmatched), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1), // map_lookup_elem
		insn(0x15, 0, 0, 2, 0),
		insn(0x79, 3, 0, 0, 0),
		insn(0x07, 3, 0, 0, 1),
		insn(0x7b, 0, 3, 0, 0),
		insn(0xbf, 1, 6, 0, 0),
		insn(0x18, 2, 1, 0, pa_unmatched), insn(0, 0, 0, 0, 0),
		insn(0xb7, 3, 0, 0, 0),
		insn(0x85, 0, 0, 0, 12), // bpf_tail_call
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
	std::vector<ebpf_inst> leaf = {
		insn(0xb7, 0, 0, 0, 7),
		insn(0x95, 0, 0, 0, 0),
	};
	int fd_u0 = bpftime_progs_create(
		-1, s0.data(), s0.size(), "unmatched_entry",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd_u1 = bpftime_progs_create(
		-1, leaf.data(), leaf.size(), "other_leaf",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	put_pa(pa_unmatched, 0, fd_u1);
	software_perf_event_sampler collector;
	auto &ctx = collector.attach_ctx();
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);
	auto *pu0 = ctx.find_instantiated_prog(fd_u0);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0, uret = 0;
		REQUIRE(pu0->bpftime_prog_exec(&dummy, sizeof(dummy), &uret) ==
			0);
		REQUIRE(uret == 7);
	}
	uint32_t uk0 = 0;
	const auto *uvals = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(pc_unmatched, &uk0));
	REQUIRE(uvals != nullptr);
	uint64_t usum = 0;
	const int real_ncpu = bpftime_possible_cpus();
	for (int c = 0; c < real_ncpu; ++c)
		usum += uvals[c];
	REQUIRE(usum == 100);
}

TEST_CASE("async exec :0 entry offload and !prog_name exclusion",
	  "[async_tailcall][tailcall]")
{
	// Match everything at entry (:0) EXCEPT sync_counter_prog.
	shm_fixture fx("*,!sync_counter*", "16", "4096");
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring != nullptr);

	int meta = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "m_ent");
	int cnt = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 2, "c_ent");
	int pc_sync = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1,
			       "pc_sync");

	// Standalone uprobe with probe_read (no bpf_tail_call) -> offloads at :0
	// with stack snapshot.
	auto meta_insns = mk_stack_and_meta_prog(meta);
	int fd_meta = bpftime_progs_create(
		-1, meta_insns.data(), meta_insns.size(), "standalone_uprobe",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	// Standalone counter prog without probe_read/tail_call -> offloads at :0
	// with 0-byte stack snapshot.
	std::vector<ebpf_inst> cprog = {
		insn(0x62, 10, 0, -4, 0),
		insn(0x18, 1, 1, 0, cnt), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1),
		insn(0x15, 0, 0, 2, 0),
		insn(0xb7, 3, 0, 0, 1),
		insn(0xdb, 0, 3, 0, 0),
		insn(0xb7, 0, 0, 0, 0),
		insn(0x95, 0, 0, 0, 0),
	};
	int fd_cnt = bpftime_progs_create(
		-1, cprog.data(), cprog.size(), "light_uprobe",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	// Excluded prog (!sync_counter*) -> stays synchronous on [0, real_ncpu).
	auto sync_insns = mk_percpu_inc_prog(pc_sync);
	int fd_sync = bpftime_progs_create(
		-1, sync_insns.data(), sync_insns.size(), "sync_counter_prog",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);

	software_perf_event_sampler collector;
	auto &ctx = collector.attach_ctx();
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);

	// 1. Standalone uprobe offloads at entry (:0) and forwards stack + meta.
	volatile uint64_t marker = 0x55aa1234deadbeefULL;
	uint8_t regs[256]{};
#if defined(__x86_64__)
	constexpr size_t sp_off = 19 * 8;
#else
	constexpr size_t sp_off = 31 * 8;
#endif
	uint64_t sp_val = reinterpret_cast<uint64_t>(&marker);
	std::memcpy(regs + sp_off, &sp_val, 8);
	attach::current_thread_attach_func_ip = 0xcafebabeULL;
	uint64_t ret = 99;
	REQUIRE(ctx.find_instantiated_prog(fd_meta)->bpftime_prog_exec(
			regs, sizeof(regs), &ret) == 0);
	attach::current_thread_attach_func_ip = 0;
	uint32_t k0 = 0, k1 = 1, k2 = 2;
	// Not yet executed until collector drains.
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) ==
		0x55aa1234deadbeefULL);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k1) > 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k2) ==
		0xcafebabeULL);

	// 2. Light uprobe without probe_read/tail_call offloads with 0B stack copy.
	//    Also verify a :0 entry-offloaded PERCPU_ARRAY counter runs on real
	//    vCPUs [0, real_ncpu) so userspace reads the exact sum after drain.
	int pc_async = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8,
				1, "pc_async");
	auto async_pc_insns = mk_percpu_inc_prog(pc_async);
	int fd_pc_async = bpftime_progs_create(
		-1, async_pc_insns.data(), async_pc_insns.size(),
		"async_percpu_uprobe",
		(int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);
	REQUIRE(ctx.find_instantiated_prog(fd_cnt)->bpftime_prog_exec(
			regs, sizeof(regs), &ret) == 0);
	uint32_t copied_stack = 999;
	for (uint32_t i = 0; i < ring->capacity; ++i)
		if (ring->slots[i].ready.load(std::memory_order_acquire))
			copied_stack = ring->slots[i].stack_len;
	REQUIRE(copied_stack == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(cnt, &k0) == 1);

	auto *ppc_async = ctx.find_instantiated_prog(fd_pc_async);
	for (int i = 0; i < 12; ++i) {
		uint64_t dummy = 0;
		REQUIRE(ppc_async->bpftime_prog_exec(&dummy, sizeof(dummy),
						     &ret) == 0);
	}
	REQUIRE(collector.drain_async_tail_calls() == 12);
	const auto *avals = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(pc_async, &k0));
	REQUIRE(avals != nullptr);
	uint64_t asum = 0;
	const int real_ncpu_async = bpftime_possible_cpus();
	for (int c = 0; c < real_ncpu_async; ++c)
		asum += avals[c];
	REQUIRE(asum == 12);

	// 3. Excluded prog (!sync_counter*) stays strictly synchronous on real vCPUs.
	const uint64_t enq_before = ring->enqueued.load();
	auto *psync = ctx.find_instantiated_prog(fd_sync);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0;
		REQUIRE(psync->bpftime_prog_exec(&dummy, sizeof(dummy), &ret) ==
			0);
	}
	REQUIRE(ring->enqueued.load() == enq_before);
	const auto *svals = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(pc_sync, &k0));
	REQUIRE(svals != nullptr);
	uint64_t ssum = 0;
	const int real_ncpu = bpftime_possible_cpus();
	for (int c = 0; c < real_ncpu; ++c)
		ssum += svals[c];
	REQUIRE(ssum == 100);
}

TEST_CASE("async tail_call real fork cross-process, SIGKILL, dead thread, SIGSTOP, and collector SIGKILL",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("*:1", "16", "4096");
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	REQUIRE(ring != nullptr);

	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 4, "out");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");
	auto s0i = mk_stage0_prog(pc, pa, 0);
	auto s1i = mk_stage1_prog(pc, out);
	int fd0 = bpftime_progs_create(-1, s0i.data(), s0i.size(), "s0",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	int fd1 = bpftime_progs_create(-1, s1i.data(), s1i.size(), "s1",
				       (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
	put_pa(pa, 0, fd1);

	software_perf_event_sampler collector;
	auto &ctx = collector.attach_ctx();
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config()) >= 0);

	// 1. Real cross-process fork offload (child opens SHM_OPEN_ONLY).
	pid_t c1 = ::fork();
	REQUIRE(c1 >= 0);
	if (c1 == 0) {
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		bpf_attach_ctx child_ctx;
		(void)child_ctx.instantiate_progs_from_handlers(
			bpftime_get_runtime_config());
		uint64_t val = 1234, ret = 0;
		auto *p = child_ctx.find_instantiated_prog(fd0);
		int rc = p ? p->bpftime_prog_exec(&val, sizeof(val), &ret) : -1;
		_exit(rc == 0 ? 0 : 2);
	}
	int st = 0;
	REQUIRE(::waitpid(c1, &st, 0) == c1);
	REQUIRE(WIFEXITED(st));
	REQUIRE(WEXITSTATUS(st) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	uint32_t k0 = 0;
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 1234);

	// 2. Producer SIGKILL while holding slot[0].lock (ready == 0).
	int pfd[2];
	REQUIRE(::pipe(pfd) == 0);
	pid_t c2 = ::fork();
	REQUIRE(c2 >= 0);
	if (c2 == 0) {
		::close(pfd[0]);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *r = shm_holder.global_shared_memory
				  .get_async_tail_call_ring();
		if (r && r->slots[0].lock.try_lock()) {
			char b = '1';
			(void)::write(pfd[1], &b, 1);
			for (;;)
				::pause();
		}
		_exit(1);
	}
	::close(pfd[1]);
	char b = 0;
	REQUIRE(::read(pfd[0], &b, 1) == 1);
	::close(pfd[0]);
	REQUIRE(::kill(c2, SIGKILL) == 0);
	REQUIRE(::waitpid(c2, &st, 0) == c2);
	// Kernel robust mutex recovery lets parent re-acquire slot[0].lock.
	REQUIRE(ring->slots[0].lock.try_lock());
	ring->slots[0].lock.unlock();

	// 3. Single thread exits while holding slot[1].lock inside live process.
	std::thread doomed([&] {
		if (ring->slots[1].lock.try_lock())
			pthread_exit(nullptr);
	});
	doomed.join();
	REQUIRE(ring->slots[1].lock.try_lock());
	ring->slots[1].lock.unlock();

	// 4. Producer SIGSTOP mid-write (>250ms): remaining slots continue
	//    uncorrupted; resumed producer commits cleanly without collision.
	REQUIRE(::pipe(pfd) == 0);
	pid_t c3 = ::fork();
	REQUIRE(c3 >= 0);
	if (c3 == 0) {
		::close(pfd[0]);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *r = shm_holder.global_shared_memory
				  .get_async_tail_call_ring();
		if (r && r->slots[0].lock.try_lock()) {
			char sig = 'S';
			(void)::write(pfd[1], &sig, 1);
			// Sleep briefly so parent can SIGSTOP us while holding lock.
			::usleep(50000);
			// After SIGCONT, populate and publish slot[0].
			auto &s = r->slots[0];
			uint64_t val = 555;
			std::memcpy(s.ctx_buf, &val, sizeof(val));
			s.ctx_len = sizeof(val);
			s.target_prog_fd = fd1;
			s.tail_call_depth = 1;
			s.executing = 0;
			// Write percpu column real_ncpu + 0 directly for fd1 to read.
			auto *pc_ptr = const_cast<uint64_t *>(
				static_cast<const uint64_t *>(
					bpftime_map_lookup_elem(pc, &k0)));
			if (pc_ptr)
				pc_ptr[r->real_ncpu + 0] = 555;
			s.ready.store(1, std::memory_order_release);
			s.lock.unlock();
			_exit(0);
		}
		_exit(2);
	}
	::close(pfd[1]);
	REQUIRE(::read(pfd[0], &b, 1) == 1);
	::close(pfd[0]);
	REQUIRE(::kill(c3, SIGSTOP) == 0);
	std::this_thread::sleep_for(std::chrono::milliseconds(250));
	// Enqueue & drain 32 other entries while c3 is stopped on slot[0].
	for (int i = 0; i < 32; ++i) {
		uint64_t val = 10, ret = 0;
		REQUIRE(ctx.find_instantiated_prog(fd0)->bpftime_prog_exec(
				&val, sizeof(val), &ret) == 0);
		collector.drain_async_tail_calls();
	}
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) ==
		1234 + 320);
	REQUIRE(::kill(c3, SIGCONT) == 0);
	REQUIRE(::waitpid(c3, &st, 0) == c3);
	REQUIRE(WIFEXITED(st));
	REQUIRE(WEXITSTATUS(st) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) ==
		1234 + 320 + 555);

	// 5. Collector SIGKILL mid-continuation (ready == 1, executing == 1):
	//    next collector skips it without re-running and increments dead_skipped.
	REQUIRE(::pipe(pfd) == 0);
	pid_t c4 = ::fork();
	REQUIRE(c4 >= 0);
	if (c4 == 0) {
		::close(pfd[0]);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *r = shm_holder.global_shared_memory
				  .get_async_tail_call_ring();
		if (r && r->slots[2].lock.try_lock()) {
			r->slots[2].target_prog_fd = fd1;
			r->slots[2].ctx_len = 8;
			r->slots[2].executing = 1;
			r->slots[2].ready.store(1, std::memory_order_release);
			char sig = 'C';
			(void)::write(pfd[1], &sig, 1);
			for (;;)
				::pause();
		}
		_exit(3);
	}
	::close(pfd[1]);
	REQUIRE(::read(pfd[0], &b, 1) == 1);
	::close(pfd[0]);
	REQUIRE(::kill(c4, SIGKILL) == 0);
	REQUIRE(::waitpid(c4, &st, 0) == c4);
	const uint64_t dead_before = ring->dead_skipped.load();
	const uint64_t out_before =
		*(const uint64_t *)bpftime_map_lookup_elem(out, &k0);
	REQUIRE(collector.drain_async_tail_calls() == 0);
	REQUIRE(ring->dead_skipped.load() == dead_before + 1);
	REQUIRE(ring->slots[2].ready.load() == 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) ==
		out_before);
}

#endif // __linux__ && (__x86_64__ || __aarch64__)
