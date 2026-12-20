#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

using namespace bpftime;
using namespace bpftime::attach::trap;
using bpftime::attach::frida_callback;

extern "C" TRAP_TEST_TARGET uint64_t
__trap_mt_target(uint64_t a, uint64_t b)
{
	asm("");
	return a ^ (b << 1);
}
// Out-of-line execution must never lose an event, no matter how many threads
// race through the probed instruction.
TEST_CASE("Trap backend: no lost events under contention")
{
	constexpr int THREADS = 8, ITERATIONS = 20000;
	std::atomic<uint64_t> entries{ 0 }, exits{ 0 }, sum_args{ 0 },
		sum_rets{ 0 }, expected_args{ 0 }, expected_rets{ 0 };
	trap_attach_impl man;
	auto addr = (void *)&__trap_mt_target;
	auto entry_cb = [&](const pt_regs &regs) {
		entries.fetch_add(1, std::memory_order_relaxed);
		sum_args.fetch_add(PT_REGS_PARM1(&regs),
				   std::memory_order_relaxed);
	};
	REQUIRE(man.create_uprobe_at(addr, frida_callback(entry_cb)) >= 0);
	auto exit_cb = [&](const pt_regs &regs) {
		exits.fetch_add(1, std::memory_order_relaxed);
		sum_rets.fetch_add(PT_REGS_RC(&regs),
				   std::memory_order_relaxed);
	};
	REQUIRE(man.create_uretprobe_at(addr, frida_callback(exit_cb)) >= 0);
	auto threads = trap_spawn_workers(THREADS, [&](int t) {
		uint64_t local_args = 0, local_rets = 0;
		for (int i = 0; i < ITERATIONS; i++) {
			uint64_t a = (uint64_t)t * ITERATIONS + i;
			local_args += a;
			local_rets += __trap_mt_target(a, i);
		}
		expected_args.fetch_add(local_args);
		expected_rets.fetch_add(local_rets);
	});
	for (auto &th : threads)
		th.join();
	REQUIRE(entries.load() == (uint64_t)THREADS * ITERATIONS);
	REQUIRE(exits.load() == (uint64_t)THREADS * ITERATIONS);
	REQUIRE(sum_args.load() == expected_args.load());
	REQUIRE(sum_rets.load() == expected_rets.load());
}
// Attaching and detaching while other threads keep calling the function must
// not crash the process or miscount events after the detach.
TEST_CASE("Trap backend: attach/detach while the function is hot")
{
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> calls{ 0 }, bad_returns{ 0 };
	auto threads = trap_spawn_workers(4, [&](int) {
		uint64_t i = 0;
		while (!stop.load(std::memory_order_relaxed)) {
			if (__trap_mt_target(i, i + 1) != (i ^ ((i + 1) << 1)))
				bad_returns.fetch_add(1,
						      std::memory_order_relaxed);
			++i;
			calls.fetch_add(1, std::memory_order_relaxed);
		}
	});
	trap_attach_impl man;
	auto addr = (void *)&__trap_mt_target;
	bool attach_ok = true, detach_ok = true, every_round_hit = true;
	for (int round = 0; round < 50; round++) {
		trap_hit_counter hits;
		int id = man.create_uprobe_at(addr, frida_callback(hits));
		if (id < 0) {
			attach_ok = false;
			break;
		}
		int rid = man.create_uretprobe_at(addr, frida_callback(hits));
		if (rid < 0) {
			attach_ok = false;
			man.detach_by_id(id);
			break;
		}
		const auto deadline = std::chrono::steady_clock::now() +
				      std::chrono::seconds(2);
		while (hits.n.load() == 0 &&
		       std::chrono::steady_clock::now() < deadline)
			std::this_thread::yield();
		if (man.detach_by_id(id) != 0 ||
		    man.detach_by_id(rid) != 0)
			detach_ok = false;
		every_round_hit = every_round_hit && hits.n.load() > 0;
	}
	stop = true;
	for (auto &th : threads)
		th.join();
	REQUIRE(attach_ok);
	REQUIRE(detach_ok);
	REQUIRE(every_round_hit);
	REQUIRE(bad_returns.load() == 0);
	REQUIRE(calls.load() > 0);
}
