#include "trap_test_common.hpp"
#include "uprobe_attach_utils.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>
#include <cstdint>
#include <functional>

using namespace bpftime;
using namespace bpftime::attach::trap;
using namespace bpftime::attach;

extern "C" TRAP_TEST_TARGET uint64_t
__trap_test_simple_add(uint64_t a, uint64_t b)
{
	asm("");
	return a * 2 + b;
}
namespace {
struct entry_capture {
	int hits = 0;
	uint64_t a = 0, b = 0;
	void operator()(const pt_regs &r)
	{
		++hits;
		a = PT_REGS_PARM1(&r);
		b = PT_REGS_PARM2(&r);
	}
};
struct return_capture {
	int hits = 0;
	uint64_t rc = 0;
	void operator()(const pt_regs &r)
	{
		++hits;
		rc = PT_REGS_RC(&r);
	}
};
} // namespace

TEST_CASE("Trap backend: uprobe attach and revert")
{
	entry_capture cap1, cap2;
	trap_attach_impl man;
	auto func_addr = find_function_addr_by_name("__trap_test_simple_add");
	REQUIRE(func_addr == (void *)&__trap_test_simple_add);
	int id1 = man.create_uprobe_at(func_addr, frida_callback(cap1));
	REQUIRE(id1 >= 0);
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 1);
	REQUIRE(cap1.a == 2333);
	REQUIRE(cap1.b == 6666);
	int id2 = man.create_uprobe_at(func_addr, frida_callback(cap2));
	REQUIRE(id2 >= 0);
	REQUIRE(id2 != id1);
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
	REQUIRE(cap2.a == 2333);
	REQUIRE(cap2.b == 6666);
	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
		REQUIRE(man.detach_by_id(id2) < 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
		REQUIRE(man.detach_by_func_addr(func_addr) < 0);
	}
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
}

TEST_CASE("Trap backend: uretprobe attach and revert")
{
	return_capture cap1, cap2;
	trap_attach_impl man;
	auto func_addr = find_function_addr_by_name("__trap_test_simple_add");
	REQUIRE(func_addr != nullptr);
	int id1 = man.create_uretprobe_at(func_addr, frida_callback(cap1));
	REQUIRE(id1 >= 0);
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 1);
	REQUIRE(cap1.rc == 2333 * 2 + 6666);
	int id2 = man.create_uretprobe_at(func_addr, frida_callback(cap2));
	REQUIRE(id2 >= 0);
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id1) == 0);
		REQUIRE(man.detach_by_id(id2) == 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	REQUIRE(__trap_test_simple_add(2333, 6666) == 2333 * 2 + 6666);
	REQUIRE(cap1.hits == 2);
	REQUIRE(cap2.hits == 1);
}

TEST_CASE("Trap backend: mixed uprobe and uretprobe")
{
	using namespace Catch::Generators;
	entry_capture entry;
	return_capture exit_cb;
	trap_attach_impl man;
	auto func_addr = find_function_addr_by_name("__trap_test_simple_add");
	REQUIRE(func_addr != nullptr);
	int id1 = man.create_uprobe_at(func_addr, frida_callback(entry));
	int id2 = man.create_uretprobe_at(func_addr, frida_callback(exit_cb));
	REQUIRE(id1 >= 0);
	REQUIRE(id2 >= 0);
	uint64_t i = GENERATE(take(10, random(0, 1000)));
	uint64_t j = GENERATE(take(10, random(0, 1000)));
	uint64_t dummy = __trap_test_simple_add(i, j);
	REQUIRE(dummy == i * 2 + j);
	REQUIRE(entry.hits == 1);
	REQUIRE(exit_cb.hits == 1);
	REQUIRE(entry.a == i);
	REQUIRE(entry.b == j);
	REQUIRE(exit_cb.rc == dummy);
	int count = 0;
	man.iterate_attaches([&](int id, const void *addr, int ty) {
		++count;
		REQUIRE(addr == func_addr);
		REQUIRE((id == id1 || id == id2));
		REQUIRE((ty == ATTACH_UPROBE || ty == ATTACH_URETPROBE));
	});
	REQUIRE(count == 2);
}

extern "C" uint64_t __trap_test_recursive(uint64_t n);
// Recurse through a volatile pointer so the optimizer cannot turn the
// recursion into a loop (which would make the function enter only once).
static uint64_t (*volatile __trap_test_recursive_ptr)(uint64_t) =
	__trap_test_recursive;
extern "C" TRAP_TEST_TARGET uint64_t __trap_test_recursive(uint64_t n)
{
	asm("");
	if (n == 0)
		return 0;
	return n + __trap_test_recursive_ptr(n - 1);
}

TEST_CASE("Trap backend: uretprobe on a recursive function")
{
	trap_hit_counter entries, exits;
	trap_attach_impl man;
	uint64_t last_ret = 0;
	auto addr = (void *)&__trap_test_recursive;
	auto recursive_exit_cb = [&](const pt_regs &regs) {
		exits(regs);
		last_ret = PT_REGS_RC(&regs);
	};
	REQUIRE(man.create_uprobe_at(addr, frida_callback(entries)) >= 0);
	REQUIRE(man.create_uretprobe_at(addr,
					 frida_callback(recursive_exit_cb)) >= 0);
	REQUIRE(__trap_test_recursive(20) == 210);
	REQUIRE(entries.n.load() == 21);
	REQUIRE(exits.n.load() == 21);
	REQUIRE(last_ret == 210);
}

TEST_CASE("Trap backend: instances are independent")
{
	trap_hit_counter count_a, count_b;
	auto addr = (void *)&__trap_test_simple_add;
	trap_attach_impl a;
	REQUIRE(a.create_uprobe_at(addr, frida_callback(count_a)) >= 0);
	{
		trap_attach_impl b;
		REQUIRE(b.create_uprobe_at(addr, frida_callback(count_b)) >= 0);
		__trap_test_simple_add(1, 2);
		REQUIRE(count_a.n.load() == 1);
		REQUIRE(count_b.n.load() == 1);
	}
	// b's probe is gone, a's still fires.
	__trap_test_simple_add(1, 2);
	REQUIRE(count_a.n.load() == 2);
	REQUIRE(count_b.n.load() == 1);
}
