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
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "perf_event_sampler.hpp"
#include "platform_utils.hpp"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

using namespace bpftime;

namespace
{
#if defined(__x86_64__)
constexpr int16_t kSpOff = 19 * 8;
#else
constexpr int16_t kSpOff = 31 * 8;
#endif

static ebpf_inst insn(uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i)
{
	return ebpf_inst{ c, d, s, o, i };
}

static void emit_lookup(std::vector<ebpf_inst> &p, int map_fd, int32_t key)
{
	p.insert(p.end(), {
		insn(0x62, 10, 0, -4, key),
		insn(0x18, 1, 1, 0, map_fd), insn(0, 0, 0, 0, 0),
		insn(0xbf, 2, 10, 0, 0), insn(0x07, 2, 0, 0, -4),
		insn(0x85, 0, 0, 0, 1), // map_lookup_elem
	});
}

static void emit_tail_call(std::vector<ebpf_inst> &p, int pa_fd, int32_t idx)
{
	p.insert(p.end(), {
		insn(0x18, 2, 1, 0, pa_fd), insn(0, 0, 0, 0, 0),
		insn(0xb7, 3, 0, 0, idx),
		insn(0x85, 0, 0, 0, 12), // bpf_tail_call
		insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0),
	});
}

struct shm_fixture {
	std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
	std::string name;
	void set_env(const char *k, const char *v)
	{
		const char *old = std::getenv(k);
		saved.push_back({ k, { old != nullptr, old ? old : "" } });
		v ? ::setenv(k, v, 1) : ::unsetenv(k);
	}
	shm_fixture(const char *rules, const char *qsize = "16",
		    const char *ssize = "4096")
	{
		static std::atomic<uint32_t> seq{ 0 };
		name = "/AsyncTcTest-" + std::to_string(::getpid()) + "-" +
		       std::to_string(seq.fetch_add(1));
		set_env("BPFTIME_GLOBAL_SHM_NAME", name.c_str() + 1);
		set_env("BPFTIME_ASYNC_EXEC", rules);
		set_env("BPFTIME_ASYNC_EXEC_QUEUE_SIZE", qsize);
		set_env("BPFTIME_ASYNC_EXEC_STACK_SIZE", ssize);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
		runtime_config cfg = construct_runtime_config_from_env();
		cfg.set_vm_name(DEFAULT_VM_NAME);
		bpftime::bpftime_set_runtime_config(std::move(cfg));
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		shm_unlink(name.c_str());
		for (auto it = saved.rbegin(); it != saved.rend(); ++it)
			it->second.first ? ::setenv(it->first.c_str(), it->second.second.c_str(), 1) :
					   ::unsetenv(it->first.c_str());
	}
};

static int make_map(bpf_map_type t, uint32_t ks, uint32_t vs, uint32_t me, const char *nm)
{
	return bpftime_maps_create(-1, nm, bpf_map_attr{ .type = (int)t, .key_size = ks, .value_size = vs, .max_ents = me });
}

static int add_prog(const std::vector<ebpf_inst> &ins, const char *nm)
{
	return bpftime_progs_create(-1, ins.data(), ins.size(), nm,
				    (int)bpf_prog_type::BPF_PROG_TYPE_KPROBE);
}

static void put_pa(int pa_fd, uint32_t idx, int32_t pfd)
{
	REQUIRE(bpftime_map_update_elem(pa_fd, &idx, &pfd, 0) == 0);
}

static uint64_t sum_percpu(int map_fd)
{
	uint32_t k0 = 0;
	const auto *vals = static_cast<const uint64_t *>(bpftime_map_lookup_elem(map_fd, &k0));
	REQUIRE(vals != nullptr);
	uint64_t s = 0;
	for (int c = 0; c < bpftime_possible_cpus(); ++c)
		s += vals[c];
	return s;
}

static std::vector<ebpf_inst> mk_stage0_prog(int pc_fd, int pa_fd, int32_t idx)
{
	std::vector<ebpf_inst> p = { insn(0xbf, 6, 1, 0, 0), insn(0x79, 7, 6, 0, 0) };
	emit_lookup(p, pc_fd, 0);
	p.insert(p.end(), { insn(0x15, 0, 0, 1, 0), insn(0x7b, 0, 7, 0, 0), insn(0xbf, 1, 6, 0, 0) });
	emit_tail_call(p, pa_fd, idx);
	return p;
}

static std::vector<ebpf_inst> mk_stage1_prog(int pc_fd, int out_fd)
{
	std::vector<ebpf_inst> p;
	emit_lookup(p, pc_fd, 0);
	p.insert(p.end(), { insn(0x15, 0, 0, 9, 0), insn(0x79, 7, 0, 0, 0) });
	emit_lookup(p, out_fd, 0);
	p.insert(p.end(), { insn(0x15, 0, 0, 1, 0), insn(0xdb, 0, 7, 0, 0),
			    insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) });
	return p;
}

static std::vector<ebpf_inst> mk_percpu_inc_prog(int pc_fd)
{
	std::vector<ebpf_inst> p;
	emit_lookup(p, pc_fd, 0);
	p.insert(p.end(), { insn(0x15, 0, 0, 3, 0), insn(0x79, 1, 0, 0, 0),
			    insn(0x07, 1, 0, 0, 1), insn(0x7b, 0, 1, 0, 0),
			    insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) });
	return p;
}

static std::vector<ebpf_inst> mk_stack_meta_prog(int out_fd)
{
	auto store = [&](std::vector<ebpf_inst> &p, int32_t k, uint8_t reg) {
		emit_lookup(p, out_fd, k);
		p.insert(p.end(), { insn(0x15, 0, 0, 1, 0), insn(0x7b, 0, reg, 0, 0) });
	};
	std::vector<ebpf_inst> p = {
		insn(0x79, 3, 1, kSpOff, 0), insn(0xbf, 1, 10, 0, 0),
		insn(0x07, 1, 0, 0, -16), insn(0xb7, 2, 0, 0, 8),
		insn(0x85, 0, 0, 0, 4), insn(0x79, 6, 10, -16, 0),
	};
	store(p, 0, 6);
	for (auto [k, hid] : { std::pair{ 1, 5 }, std::pair{ 2, 173 }, std::pair{ 3, 174 } }) {
		p.push_back(insn(0x85, 0, 0, 0, hid));
		p.push_back(insn(0xbf, 6, 0, 0, 0));
		store(p, k, 6);
	}
	p.insert(p.end(), { insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) });
	return p;
}
} // namespace

TEST_CASE("async tail_call OFF preserves strict 1:1 vCPU layout",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx(nullptr);
	
	REQUIRE(bpftime_async_ring() == nullptr);
	REQUIRE(bpftime_vcpu_slot_count() == bpftime_possible_cpus());
}

TEST_CASE("async tail_call rule parsing, nth trigger, and eligibility audit",
	  "[async_tailcall][tailcall]")
{
	AsyncRule rs[16];
	REQUIRE(bpftime_rs_rules(
			"#4:2, unwind*:1, entry_prog", rs, 16) == 3);
	REQUIRE(rs[0].is_index);
	REQUIRE(rs[0].prog_index == 4);
	REQUIRE(rs[0].nth == 2);
	REQUIRE(!rs[1].is_index);
	REQUIRE(std::string(rs[1].pattern) == "unwind*");
	REQUIRE(rs[1].nth == 1);
	REQUIRE(!rs[2].is_index);
	REQUIRE(std::string(rs[2].pattern) == "entry_prog");
	REQUIRE(rs[2].nth == 0);

	std::vector<ebpf_inst> ok = { insn(0x85, 0, 0, 0, 12), insn(0x95, 0, 0, 0, 0) };
	const uint8_t okb = bpftime_audit_async_insns(ok.data(), ok.size());
	REQUIRE((okb & ASYNC_AUDIT_ELIGIBLE) != 0);
	REQUIRE((okb & ASYNC_AUDIT_TAIL_CALL) != 0);
	REQUIRE((okb & ASYNC_AUDIT_NEEDS_STACK) != 0);

	std::vector<ebpf_inst> pure = { insn(0xb7, 0, 0, 0, 42), insn(0x95, 0, 0, 0, 0) };
	const uint8_t pb = bpftime_audit_async_insns(pure.data(), pure.size());
	REQUIRE(pb == ASYNC_AUDIT_ELIGIBLE);

	for (int32_t bad_h : { 15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187 }) {
		std::vector<ebpf_inst> bad = { insn(0x85, 0, 0, 0, bad_h), insn(0x95, 0, 0, 0, 0) };
		REQUIRE((bpftime_audit_async_insns(bad.data(), bad.size()) & ASYNC_AUDIT_ELIGIBLE) == 0);
	}
	std::vector<ebpf_inst> callx = { insn(0x8d, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) };
	REQUIRE(bpftime_audit_async_insns(callx.data(), callx.size()) == 0);

	// nth=2: hop 1 stays sync, hop 2 offloads; transitive PROG_ARRAY invalidation restores sync.
	shm_fixture fx2("*:2");
	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 4, "out");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");
	std::vector<ebpf_inst> h1i;
	emit_tail_call(h1i, pa, 2);
	int fd0 = add_prog(mk_stage0_prog(pc, pa, 1), "s0");
	int fd1 = add_prog(h1i, "h1");
	int fd2 = add_prog(mk_stage1_prog(pc, out), "s2");
	put_pa(pa, 1, fd1);
	put_pa(pa, 2, fd2);

	software_perf_event_sampler collector;
	auto *ctx = collector.attach_ctx();
	REQUIRE(bpftime_ctx_run(ctx,2,-1) >= 0);
	uint64_t arg = 77, ret = 0;
	REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd0),&arg, sizeof(arg),&ret,false,nullptr) == 0);
	auto *ring = bpftime_async_ring();
	uint32_t k0 = 0;
	REQUIRE(std::atomic_ref(ring->enqueued).load() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 77);

	int fd_bad = add_prog({ insn(0x85, 0, 0, 0, 36), insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) }, "bad");
	put_pa(pa, 5, fd_bad);
	arg = 23;
	REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd0),&arg, sizeof(arg),&ret,false,nullptr) == 0);
	REQUIRE(std::atomic_ref(ring->enqueued).load() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 100);
}

TEST_CASE("async tail_call multithread handoff, stack snapshot, saturation PERCPU sum, and slow collector",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("*:1", "16", "4096");
	auto *ring = bpftime_async_ring();
	REQUIRE(ring != nullptr);

	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int sync_pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "sync_pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "out");
	int meta = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "meta");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");

	std::vector<ebpf_inst> s0_meta;
	emit_tail_call(s0_meta, pa, 1);
	int fd0 = add_prog(mk_stage0_prog(pc, pa, 0), "s0");
	int fd1 = add_prog(mk_stage1_prog(pc, out), "s1");
	int fd_inc = add_prog(mk_percpu_inc_prog(sync_pc), "inc");
	int fd_m0 = add_prog(s0_meta, "m0");
	int fd_m1 = add_prog(mk_stack_meta_prog(meta), "m1");
	put_pa(pa, 0, fd1);
	put_pa(pa, 1, fd_m1);

	software_perf_event_sampler collector;
	auto *ctx = collector.attach_ctx();
	REQUIRE(bpftime_ctx_run(ctx,2,-1) >= 0);

	// 1. Stack snapshot + helper forwarding (ktime, func_ip).
	volatile uint64_t marker = 0x1122334455667788ULL;
	uint8_t regs[256]{};
	uint64_t sp_val = reinterpret_cast<uint64_t>(&marker);
	std::memcpy(regs + kSpOff, &sp_val, 8);
	attach::current_thread_attach_func_ip = 0xdeadbeefULL;
	uint64_t ret = 0;
	REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd_m0),regs, sizeof(regs),&ret,false,nullptr) == 0);
	attach::current_thread_attach_func_ip = 0;
	REQUIRE(collector.drain_async_tail_calls() == 1);
	uint32_t k0 = 0, k1 = 1, k2 = 2;
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) == 0x1122334455667788ULL);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k1) > 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k2) == 0xdeadbeefULL);

	// 2. Saturate all 16 slots -> non-tail-call PERCPU_ARRAY stays exact (100/100).
	for (int i = 0; i < 16; ++i) {
		uint64_t v = 1;
		REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd0),&v, sizeof(v),&ret,false,nullptr) == 0);
	}
	auto *p_inc = bpftime_program(ctx,fd_inc);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0;
		REQUIRE(bpftime_rs_exec(p_inc,&dummy, sizeof(dummy),&ret,false,nullptr) == 0);
	}
	REQUIRE(sum_percpu(sync_pc) == 100);

	// 3. Slow collector preserves all 16 queued items; overflow falls back synchronously.
	*(uint64_t *)bpftime_map_lookup_elem(out, &k0) = 0;
	const uint64_t fb0 = std::atomic_ref(ring->sync_fallbacks).load(), dead0 = std::atomic_ref(ring->dead_skipped).load();
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	for (int i = 0; i < 5; ++i) {
		uint64_t v = 5;
		REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd0),&v, sizeof(v),&ret,false,nullptr) == 0);
	}
	REQUIRE(std::atomic_ref(ring->sync_fallbacks).load() >= fb0 + 5);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 25);
	size_t drained = 0;
	while (size_t d = collector.drain_async_tail_calls())
		drained += d;
	REQUIRE(drained == 16);
	REQUIRE(std::atomic_ref(ring->dead_skipped).load() == dead0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 41);

	// 4. Multi-thread stress (bounded to real_ncpu).
	*(uint64_t *)bpftime_map_lookup_elem(out, &k0) = 0;
	std::atomic<bool> stop{ false };
	std::thread drainer([&] {
		while (!stop.load(std::memory_order_acquire))
			if (collector.drain_async_tail_calls() == 0)
				std::this_thread::yield();
		while (collector.drain_async_tail_calls() > 0) {}
	});
	const int n_threads = std::min(8, std::max(1, bpftime_possible_cpus()));
	std::vector<std::thread> workers;
	for (int t = 0; t < n_threads; ++t) {
		workers.emplace_back([&] {
			auto *p0 = bpftime_program(ctx,fd0);
			uint64_t r = 0;
			for (uint64_t i = 1; i <= 50; ++i)
				(void)bpftime_rs_exec(p0,&i, sizeof(i),&r,false,nullptr);
		});
	}
	for (auto &w : workers)
		w.join();
	stop.store(true, std::memory_order_release);
	drainer.join();
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) ==
		static_cast<uint64_t>(n_threads) * 1275ULL);
}

TEST_CASE("async tail_call keeps unmatched tail-call PERCPU_ARRAY visible to userspace",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("stage1:1", "16", "4096");
	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc_unm");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 4, "pa_unm");
	std::vector<ebpf_inst> s0 = { insn(0xbf, 6, 1, 0, 0) };
	emit_lookup(s0, pc, 0);
	s0.insert(s0.end(), { insn(0x15, 0, 0, 2, 0), insn(0x79, 3, 0, 0, 0),
			      insn(0x07, 3, 0, 0, 1), insn(0x7b, 0, 3, 0, 0),
			      insn(0xbf, 1, 6, 0, 0) });
	emit_tail_call(s0, pa, 0);
	int fd_u0 = add_prog(s0, "unmatched_entry");
	int fd_u1 = add_prog({ insn(0xb7, 0, 0, 0, 7), insn(0x95, 0, 0, 0, 0) }, "other_leaf");
	put_pa(pa, 0, fd_u1);
	software_perf_event_sampler collector;
	auto *ctx = collector.attach_ctx();
	REQUIRE(bpftime_ctx_run(ctx,2,-1) >= 0);
	auto *pu0 = bpftime_program(ctx,fd_u0);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0, uret = 0;
		REQUIRE(bpftime_rs_exec(pu0,&dummy, sizeof(dummy),&uret,false,nullptr) == 0);
		REQUIRE(uret == 7);
	}
	REQUIRE(sum_percpu(pc) == 100);
}

TEST_CASE("async exec :0 entry offload, auto 0B stack skip, PERCPU visibility, and allowlist isolation",
	  "[async_tailcall][tailcall]")
{
	// Positive allowlist: offload async_* uprobes at :0; unlisted sync_counter stays sync.
	shm_fixture fx("async_*", "16", "4096");
	auto *ring = bpftime_async_ring();
	REQUIRE(ring != nullptr);

	int meta = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 8, "m_ent");
	int cnt = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 2, "c_ent");
	int pc_async = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc_async");
	int pc_sync = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc_sync");

	std::vector<ebpf_inst> cprog;
	emit_lookup(cprog, cnt, 0);
	cprog.insert(cprog.end(), { insn(0x15, 0, 0, 2, 0), insn(0xb7, 3, 0, 0, 1),
				    insn(0xdb, 0, 3, 0, 0), insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0) });

	int fd_meta = add_prog(mk_stack_meta_prog(meta), "async_standalone_uprobe");
	int fd_cnt = add_prog(cprog, "async_light_uprobe");
	int fd_pc_async = add_prog(mk_percpu_inc_prog(pc_async), "async_percpu_uprobe");
	int fd_sync = add_prog(mk_percpu_inc_prog(pc_sync), "sync_counter_prog");

	software_perf_event_sampler collector;
	auto *ctx = collector.attach_ctx();
	REQUIRE(bpftime_ctx_run(ctx,2,-1) >= 0);

	// 1. Standalone :0 uprobe with probe_read forwards stack + metadata.
	volatile uint64_t marker = 0x55aa1234deadbeefULL;
	uint8_t regs[256]{};
	uint64_t sp_val = reinterpret_cast<uint64_t>(&marker);
	std::memcpy(regs + kSpOff, &sp_val, 8);
	attach::current_thread_attach_func_ip = 0xcafebabeULL;
	uint64_t ret = 99;
	REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd_meta),regs, sizeof(regs),&ret,false,nullptr) == 0);
	attach::current_thread_attach_func_ip = 0;
	uint32_t k0 = 0, k1 = 1, k2 = 2;
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k0) == 0x55aa1234deadbeefULL);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k1) > 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(meta, &k2) == 0xcafebabeULL);

	// 2. Light :0 uprobe copies 0 stack bytes; :0 PERCPU_ARRAY runs on real vCPUs.
	REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd_cnt),regs, sizeof(regs),&ret,false,nullptr) == 0);
	uint32_t copied_stack = 999;
	for (uint32_t i = 0; i < ring->capacity; ++i)
		if (bpftime_async_slot(i)->frame.ready.load(std::memory_order_acquire))
			copied_stack = bpftime_async_slot(i)->frame.stack_len;
	REQUIRE(copied_stack == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(cnt, &k0) == 1);

	auto *ppc_async = bpftime_program(ctx,fd_pc_async);
	for (int i = 0; i < 12; ++i) {
		uint64_t dummy = 0;
		REQUIRE(bpftime_rs_exec(ppc_async,&dummy, sizeof(dummy),&ret,false,nullptr) == 0);
	}
	REQUIRE(collector.drain_async_tail_calls() == 12);
	REQUIRE(sum_percpu(pc_async) == 12);

	// 3. Unlisted prog stays strictly synchronous on real vCPUs (0 enqueued).
	const uint64_t enq0 = std::atomic_ref(ring->enqueued).load();
	auto *psync = bpftime_program(ctx,fd_sync);
	for (int i = 0; i < 100; ++i) {
		uint64_t dummy = 0;
		REQUIRE(bpftime_rs_exec(psync,&dummy, sizeof(dummy),&ret,false,nullptr) == 0);
	}
	REQUIRE(std::atomic_ref(ring->enqueued).load() == enq0);
	REQUIRE(sum_percpu(pc_sync) == 100);
}

TEST_CASE("async tail_call real fork cross-process, SIGKILL, dead thread, SIGSTOP, and collector SIGKILL",
	  "[async_tailcall][tailcall]")
{
	shm_fixture fx("*:1", "16", "4096");
	auto *ring = bpftime_async_ring();
	REQUIRE(ring != nullptr);

	int pc = make_map(bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, 4, 8, 1, "pc");
	int out = make_map(bpf_map_type::BPF_MAP_TYPE_ARRAY, 4, 8, 4, "out");
	int pa = make_map(bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, 4, 4, 8, "pa");
	int fd0 = add_prog(mk_stage0_prog(pc, pa, 0), "s0");
	int fd1 = add_prog(mk_stage1_prog(pc, out), "s1");
	put_pa(pa, 0, fd1);

	software_perf_event_sampler collector;
	auto *ctx = collector.attach_ctx();
	REQUIRE(bpftime_ctx_run(ctx,2,-1) >= 0);

	auto fork_ready = [](auto &&child_fn) -> pid_t {
		int pfd[2];
		REQUIRE(::pipe(pfd) == 0);
		pid_t pid = ::fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			::close(pfd[0]);
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
			child_fn(pfd[1]);
			_exit(1);
		}
		::close(pfd[1]);
		char b = 0;
		REQUIRE(::read(pfd[0], &b, 1) == 1);
		::close(pfd[0]);
		return pid;
	};

	uint32_t k0 = 0;
	int st = 0;
	// 1. Cross-process fork offload.
	pid_t c1 = ::fork();
	REQUIRE(c1 >= 0);
	if (c1 == 0) {
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto *child_ctx=bpftime_attach_ctx_create();
		(void)bpftime_ctx_run(child_ctx,2,-1);
		uint64_t val = 1234, ret = 0;
		auto *p = bpftime_program(child_ctx,fd0);
		_exit((p && bpftime_rs_exec(p,&val, sizeof(val),&ret,false,nullptr) == 0) ? 0 : 2);
	}
	REQUIRE(::waitpid(c1, &st, 0) == c1);
	REQUIRE(WIFEXITED(st));
	REQUIRE(WEXITSTATUS(st) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 1234);

	// 2. Producer SIGKILL holding slot[0].lock.
	pid_t c2 = fork_ready([&](int wfd) {
		auto *r = bpftime_async_ring();
		if (r && bpftime_shm_lock_try_acquire(&bpftime_async_slot(0)->lock)) {
			(void)::write(wfd, "1", 1);
			for (;;) ::pause();
		}
	});
	REQUIRE(::kill(c2, SIGKILL) == 0);
	REQUIRE(::waitpid(c2, &st, 0) == c2);
	REQUIRE(bpftime_shm_lock_try_acquire(&bpftime_async_slot(0)->lock));
	bpftime_shm_lock_release(&bpftime_async_slot(0)->lock);

	// 3. Thread exits holding slot[1].lock.
	std::thread([&] {
		if (bpftime_shm_lock_try_acquire(&bpftime_async_slot(1)->lock))
			pthread_exit(nullptr);
	}).join();
	REQUIRE(bpftime_shm_lock_try_acquire(&bpftime_async_slot(1)->lock));
	bpftime_shm_lock_release(&bpftime_async_slot(1)->lock);

	// 4. Producer SIGSTOP mid-write (>250ms) + SIGCONT commits without collision.
	pid_t c3 = fork_ready([&](int wfd) {
		auto *r = bpftime_async_ring();
		if (r && bpftime_shm_lock_try_acquire(&bpftime_async_slot(0)->lock)) {
			(void)::write(wfd, "S", 1);
			::usleep(50000);
			auto &s = bpftime_async_slot(0)->frame;
			uint64_t val = 555;
			std::memcpy(s.ctx_buf, &val, sizeof(val));
			s.ctx_len = sizeof(val);
			s.target_prog_fd = fd1;
			s.tail_call_depth = 1;
			s.executing = 0;
			if (auto *p = const_cast<uint64_t *>(static_cast<const uint64_t *>(
				    bpftime_map_lookup_elem(pc, &k0))))
				p[r->real_ncpu + 0] = 555;
			s.ready.store(1, std::memory_order_release);
			bpftime_shm_lock_release(&bpftime_async_slot(0)->lock);
			_exit(0);
		}
	});
	REQUIRE(::kill(c3, SIGSTOP) == 0);
	std::this_thread::sleep_for(std::chrono::milliseconds(250));
	for (int i = 0; i < 32; ++i) {
		uint64_t val = 10, ret = 0;
		REQUIRE(bpftime_rs_exec(bpftime_program(ctx,fd0),&val, sizeof(val),&ret,false,nullptr) == 0);
		collector.drain_async_tail_calls();
	}
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 1234 + 320);
	REQUIRE(::kill(c3, SIGCONT) == 0);
	REQUIRE(::waitpid(c3, &st, 0) == c3);
	REQUIRE(WIFEXITED(st));
	REQUIRE(WEXITSTATUS(st) == 0);
	REQUIRE(collector.drain_async_tail_calls() == 1);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == 1234 + 320 + 555);

	// 5. Collector SIGKILL mid-continuation (executing == 1) skipped cleanly.
	pid_t c4 = fork_ready([&](int wfd) {
		auto *r = bpftime_async_ring();
		if (r && bpftime_shm_lock_try_acquire(&bpftime_async_slot(2)->lock)) {
			bpftime_async_slot(2)->frame.target_prog_fd = fd1;
			bpftime_async_slot(2)->frame.ctx_len = 8;
			bpftime_async_slot(2)->frame.executing = 1;
			bpftime_async_slot(2)->frame.ready.store(1, std::memory_order_release);
			(void)::write(wfd, "C", 1);
			for (;;) ::pause();
		}
	});
	REQUIRE(::kill(c4, SIGKILL) == 0);
	REQUIRE(::waitpid(c4, &st, 0) == c4);
	const uint64_t dead0 = std::atomic_ref(ring->dead_skipped).load();
	const uint64_t out0 = *(const uint64_t *)bpftime_map_lookup_elem(out, &k0);
	REQUIRE(collector.drain_async_tail_calls() == 0);
	REQUIRE(std::atomic_ref(ring->dead_skipped).load() == dead0 + 1);
	REQUIRE(bpftime_async_slot(2)->frame.ready.load() == 0);
	REQUIRE(*(const uint64_t *)bpftime_map_lookup_elem(out, &k0) == out0);
}

#endif // __linux__ && (__x86_64__ || __aarch64__)
