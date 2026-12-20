#include "frida_attach_utils.hpp"
#include <frida_uprobe_attach_impl.hpp>
#include "catch2/catch_test_macros.hpp"
#include <cstdint>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>

#if !defined(__x86_64__) && defined(_M_X64)
#error Only supports x86_64
#endif

using namespace bpftime;
using namespace bpftime::attach;

extern "C" __attribute__((__noinline__)) uint64_t
__test_simple_add(uint64_t a, uint64_t b)
{
	asm("");
	return a * 2 + b;
}

namespace {
struct entry_capture {
	int hits = 0;
	uint64_t a = 0, b = 0;
	void operator()(const pt_regs &regs)
	{
		++hits;
		a = PT_REGS_PARM1(&regs);
		b = PT_REGS_PARM2(&regs);
	}
};
struct return_capture {
	int hits = 0;
	uint64_t rc = 0;
	void operator()(const pt_regs &regs)
	{
		++hits;
		rc = PT_REGS_RC(&regs);
	}
};
} // namespace

TEST_CASE("Test attaching uprobing programs and reverting")
{
	entry_capture cap1, cap2;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");
	REQUIRE(func_addr != 0);
	int id1 = man.create_uprobe_at(func_addr,
				       [&](const pt_regs &r) { cap1(r); });
	REQUIRE(id1 >= 0);
	uint64_t ret = __test_simple_add(2333, 6666);
	REQUIRE(cap1.hits == 1);
	REQUIRE(cap1.a == 2333);
	REQUIRE(cap1.b == 6666);
	REQUIRE(ret == 2333 * 2 + 6666);

	int id2 = man.create_uprobe_at(func_addr,
				       [&](const pt_regs &r) { cap2(r); });
	REQUIRE(id2 >= 0);
	ret = __test_simple_add(2333, 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
	REQUIRE(cap2.a == 2333);
	REQUIRE(cap2.b == 6666);
	REQUIRE(ret == 2333 * 2 + 6666);

	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	SECTION("Detach during dispatch")
	{
		auto detach = [&](const pt_regs &) {
			man.detach_by_func_addr(func_addr);
		};
		REQUIRE(man.create_uprobe_at(func_addr, detach) >= 0);
		REQUIRE(man.create_uprobe_at(func_addr, std::ref(cap2)) >= 0);
		REQUIRE(__test_simple_add(1, 2) == 4);
		REQUIRE(cap2.hits == 2);
		return;
	}
	ret = __test_simple_add(2333, 6666);
	REQUIRE(ret == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
}

TEST_CASE("Test uretprobe and reverting")
{
	return_capture cap1, cap2;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");
	REQUIRE(func_addr != 0);
	int id1 = man.create_uretprobe_at(func_addr,
					  [&](const pt_regs &r) { cap1(r); });
	REQUIRE(id1 >= 0);
	uint64_t dummy = __test_simple_add(2333, 6666);
	REQUIRE(cap1.hits == 1);
	REQUIRE(dummy == 2333 * 2 + 6666);
	REQUIRE(cap1.rc == dummy);

	int id2 = man.create_uretprobe_at(func_addr,
					  [&](const pt_regs &r) { cap2(r); });
	REQUIRE(id2 >= 0);
	dummy = __test_simple_add(2333, 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
	REQUIRE(cap1.rc == 2333 * 2 + 6666);
	REQUIRE(cap2.rc == 2333 * 2 + 6666);

	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	dummy = __test_simple_add(2333, 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
}

TEST_CASE("Test the mix usage of uprobe and uretprobe")
{
	using namespace Catch::Generators;
	entry_capture entry;
	return_capture exit_cb;
	frida_attach_impl man;
	auto func_addr = find_function_addr_by_name("__test_simple_add");
	REQUIRE(func_addr != 0);
	int id1 = man.create_uprobe_at(func_addr,
				       [&](const pt_regs &r) { entry(r); });
	REQUIRE(id1 >= 0);
	int id2 = man.create_uretprobe_at(
		func_addr, [&](const pt_regs &r) { exit_cb(r); });
	REQUIRE(id2 >= 0);
	uint64_t i = GENERATE(take(10, random(0, 1000)));
	uint64_t j = GENERATE(take(10, random(0, 1000)));
	uint64_t dummy = __test_simple_add(i, j);
	REQUIRE(dummy == i * 2 + j);
	REQUIRE(entry.hits == 1);
	REQUIRE(exit_cb.hits == 1);
	REQUIRE(entry.a == i);
	REQUIRE(entry.b == j);
	REQUIRE(exit_cb.rc == dummy);
}
