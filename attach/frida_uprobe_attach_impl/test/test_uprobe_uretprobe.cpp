#include "frida_attach_utils.hpp"
#include <frida_uprobe_attach_impl.hpp>
#include "catch2/catch_message.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>

#if !defined(__x86_64__) && defined(_M_X64)
#error Only supports x86_64
#endif

using namespace bpftime;
using namespace bpftime::attach;


extern "C" __attribute__((__noinline__))  uint64_t __test_simple_add(uint64_t a,
								    uint64_t b)
{
	// Forbid inline
	asm("");
	return a * 2 + b;
}

TEST_CASE("Test attaching uprobing programs and reverting")
{
	int invoke_times = 0;
	uint64_t a, b;
	uint64_t a2, b2;
	uint64_t ret;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");

	REQUIRE(func_addr != 0);
	int id1 = man.create_uprobe_at(func_addr, [&](const pt_regs &regs) {
		invoke_times++;
		a = PT_REGS_PARM1(&regs);
		b = PT_REGS_PARM2(&regs);
	});
	INFO("id1=" << id1);
	REQUIRE(id1 >= 0);
	ret = __test_simple_add(2333, 6666);
	REQUIRE(invoke_times == 1);
	REQUIRE(a == 2333);
	REQUIRE(b == 6666);
	REQUIRE(ret == 2333 * 2 + 6666);
	invoke_times = 0;

	a = b = 0;
	int id2 = man.create_uprobe_at(func_addr, [&](const pt_regs &regs) {
		invoke_times++;
		a2 = PT_REGS_PARM1(&regs);
		b2 = PT_REGS_PARM2(&regs);
	});
	INFO("id2=" << id2);
	REQUIRE(id2 >= 0);
	ret = __test_simple_add(2333, 6666);
	REQUIRE(invoke_times == 2);
	REQUIRE(a == 2333);
	REQUIRE(b == 6666);
	REQUIRE(a2 == 2333);
	REQUIRE(b2 == 6666);
	REQUIRE(ret == 2333 * 2 + 6666);
	// Revert them
	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	invoke_times = 0;
	a = b = a2 = b2 = 0;
	ret = __test_simple_add(2333, 6666);
	REQUIRE(ret == 2333 * 2 + 6666);
	REQUIRE(a == 0);
	REQUIRE(b == 0);
	REQUIRE(a2 == 0);
	REQUIRE(b2 == 0);
	REQUIRE(invoke_times == 0);
}

TEST_CASE("Test uretprobe and reverting")
{
	int invoke_times = 0;
	uint64_t dummy;
	uint64_t ret1, ret2;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");

	REQUIRE(func_addr != 0);
	int id1 = man.create_uretprobe_at(func_addr, [&](const pt_regs &regs) {
		invoke_times++;
		ret1 = PT_REGS_RC(&regs);
	});
	INFO("id1=" << id1);
	REQUIRE(id1 >= 0);
	dummy = __test_simple_add(2333, 6666);
	REQUIRE(invoke_times == 1);
	REQUIRE(dummy == 2333 * 2 + 6666);
	REQUIRE(ret1 == dummy);
	invoke_times = 0;
	ret1 = 0;
	dummy = 0;
	int id2 = man.create_uretprobe_at(func_addr, [&](const pt_regs &regs) {
		invoke_times++;
		ret2 = PT_REGS_RC(&regs);
	});
	INFO("id2=" << id2);
	REQUIRE(id2 >= 0);
	dummy = __test_simple_add(2333, 6666);
	REQUIRE(invoke_times == 2);
	REQUIRE(dummy == ret1);
	REQUIRE(ret1 == 2333 * 2 + 6666);
	REQUIRE(ret2 == 2333 * 2 + 6666);
	// Revert them
	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	invoke_times = 0;
	ret1 = ret2 = 0;
	dummy = __test_simple_add(2333, 6666);
	REQUIRE(ret1 == 0);
	REQUIRE(ret2 == 0);

	REQUIRE(invoke_times == 0);
}

TEST_CASE("Test the mix usage of uprobe and uretprobe")
{
	using namespace Catch::Generators;
	int uprobe_invoke_times = 0;
	int uretprobe_invoke_times = 0;
	uint64_t a = 0, b = 0, ret = 0;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");

	REQUIRE(func_addr != 0);
	int id1 = man.create_uprobe_at(func_addr, [&](const pt_regs &regs) {
		uprobe_invoke_times++;
		a = PT_REGS_PARM1(&regs);
		b = PT_REGS_PARM2(&regs);
	});
	REQUIRE(id1 >= 0);

	int id2 = man.create_uretprobe_at(func_addr, [&](const pt_regs &regs) {
		uretprobe_invoke_times++;
		ret = PT_REGS_RC(&regs);
	});
	REQUIRE(id2 >= 0);
	uint64_t i = GENERATE(take(10, random(0, 1000)));
	uint64_t j = GENERATE(take(10, random(0, 1000)));
	uint64_t expected_sum = i * 2 + j;
	uint64_t dummy = __test_simple_add(i, j);
	REQUIRE(dummy == expected_sum);
	REQUIRE(uprobe_invoke_times == 1);
	REQUIRE(uretprobe_invoke_times == 1);
	REQUIRE(a == i);
	REQUIRE(b == j);
	REQUIRE(ret == dummy);
}

#if defined(__linux__) && defined(__x86_64__)
#include <atomic>
#include <cstdlib>
#include <thread>
#include <vector>

extern "C" __attribute__((noinline)) double
__test_fast_uprobe_abi(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
		       uint64_t a5, uint64_t a6, double f0, double f1,
		       double f2, double f3)
{
	asm volatile(""
		     : "+r"(a1), "+r"(a2), "+r"(a3), "+r"(a4), "+r"(a5),
		       "+r"(a6), "+x"(f0), "+x"(f1), "+x"(f2), "+x"(f3));
	return static_cast<double>(a1 + a2 + a3 + a4 + a5 + a6) +
	       f0 * 2.0 + f1 * 3.0 + f2 * 5.0 + f3 * 7.0;
}

TEST_CASE("Fast uprobe trampoline preserves GP/XMM arguments and user selectors")
{
	frida_attach_impl man;
	auto *fn = reinterpret_cast<void *>(&__test_fast_uprobe_abi);
	pt_regs seen{};
	int hits = 0;

	int id = man.create_uprobe_at(fn, [&](const pt_regs &regs) {
		seen = regs;
		++hits;
	});
	REQUIRE(id >= 0);

	double got = __test_fast_uprobe_abi(1, 2, 3, 4, 5, 6, 1.5, 2.5, 3.5, 4.5);
	REQUIRE(got == (21.0 + 3.0 + 7.5 + 17.5 + 31.5));
	REQUIRE(hits == 1);
	REQUIRE(PT_REGS_PARM1(&seen) == 1);
	REQUIRE(PT_REGS_PARM2(&seen) == 2);
	REQUIRE(PT_REGS_PARM3(&seen) == 3);
	REQUIRE(PT_REGS_PARM4(&seen) == 4);
	REQUIRE(PT_REGS_PARM5(&seen) == 5);
	REQUIRE(PT_REGS_PARM6(&seen) == 6);
	REQUIRE(seen.ip == reinterpret_cast<uintptr_t>(fn));
	REQUIRE(seen.cs == 0x33);
	REQUIRE(seen.ss == 0x2b);
	REQUIRE(seen.sp != 0);

	// Attaching a uretprobe onto the same function transparently downgrades
	// from replace_fast to probe+call listeners while preserving both probes.
	int ret_hits = 0;
	int ret_id = man.create_uretprobe_at(fn, [&](const pt_regs &) {
		++ret_hits;
	});
	REQUIRE(ret_id >= 0);
	got = __test_fast_uprobe_abi(2, 3, 4, 5, 6, 7, 1.0, 2.0, 3.0, 4.0);
	REQUIRE(got == (27.0 + 2.0 + 6.0 + 15.0 + 28.0));
	REQUIRE(hits == 2);
	REQUIRE(ret_hits == 1);

	REQUIRE(man.detach_by_id(ret_id) == 0);
	REQUIRE(man.detach_by_id(id) == 0);
	hits = 0;
	got = __test_fast_uprobe_abi(10, 20, 30, 40, 50, 60, 1.0, 1.0, 1.0, 1.0);
	REQUIRE(got == 227.0);
	REQUIRE(hits == 0);
}

TEST_CASE("Fast uprobe trampoline handles concurrent calls across fresh threads")
{
	frida_attach_impl man;
	auto *fn = reinterpret_cast<void *>(&__test_fast_uprobe_abi);
	std::atomic<uint64_t> hits{ 0 };
	int id = man.create_uprobe_at(fn, [&](const pt_regs &regs) {
		if (PT_REGS_PARM1(&regs) == 42)
			hits.fetch_add(1, std::memory_order_relaxed);
	});
	REQUIRE(id >= 0);

	constexpr int kThreads = 4;
	constexpr int kIters = 2000;
	std::vector<std::thread> workers;
	for (int t = 0; t < kThreads; ++t) {
		workers.emplace_back([t]() {
			for (int i = 0; i < kIters; ++i) {
				double got = __test_fast_uprobe_abi(
					42, t, i, 1, 2, 3, 0.5, 1.0, 1.5, 2.0);
				REQUIRE(got ==
					static_cast<double>(48 + t + i) + 25.5);
			}
		});
	}
	for (auto &w : workers)
		w.join();
	REQUIRE(hits.load(std::memory_order_relaxed) ==
		static_cast<uint64_t>(kThreads * kIters));
	REQUIRE(man.detach_by_id(id) == 0);
}

TEST_CASE("BPFTIME_FRIDA_FAST_UPROBE=0 falls back to probe listener cleanly")
{
	setenv("BPFTIME_FRIDA_FAST_UPROBE", "0", 1);
	frida_attach_impl man;
	auto *fn = reinterpret_cast<void *>(&__test_fast_uprobe_abi);
	int hits = 0;
	uint64_t p1 = 0;
	int id = man.create_uprobe_at(fn, [&](const pt_regs &regs) {
		++hits;
		p1 = PT_REGS_PARM1(&regs);
	});
	REQUIRE(id >= 0);
	double got = __test_fast_uprobe_abi(7, 0, 0, 0, 0, 0, 1.0, 0.0, 0.0, 0.0);
	unsetenv("BPFTIME_FRIDA_FAST_UPROBE");
	REQUIRE(got == 9.0);
	REQUIRE(hits == 1);
	REQUIRE(p1 == 7);
	REQUIRE(man.detach_by_id(id) == 0);
}
#endif
