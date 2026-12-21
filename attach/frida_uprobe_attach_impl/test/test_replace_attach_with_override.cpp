#include "common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include <frida_uprobe_attach_impl.hpp>
#include <spdlog/spdlog.h>
#include <thread>
#include <cerrno>
#if !defined(__x86_64__) && defined(_M_X64)
#error Only supports x86_64
#endif

using namespace bpftime::attach;
extern "C" BPFTIME_TEST_PROBE_TARGET uint64_t
__bpftime_func_to_replace(uint64_t a, uint64_t b)
{
	asm("");
	return (a << 32) | b;
}
__attribute__((__noinline__, noinline)) static uint64_t
call_replace_func(uint64_t a, uint64_t b)
{
	return __bpftime_func_to_replace(a, b);
}
extern "C" uint64_t bpftime_set_retval(uint64_t value) noexcept;

TEST_CASE("Test attaching replace programs and revert")
{
	frida_attach_impl man;
	auto func_addr =
		find_function_addr_by_name("__bpftime_func_to_replace");
	REQUIRE(func_addr != nullptr);
	const uint64_t a = 0xabce;
	const uint64_t b = 0x1234;
	const uint64_t expected_result = (a << 32) | b;
	REQUIRE(__bpftime_func_to_replace(a, b) == expected_result);
	int invoke_times = 0;
	int id = man.create_uprobe_override_at(
		func_addr, [&](const bpftime::pt_regs &regs) {
			invoke_times++;
			bpftime_set_retval(PT_REGS_PARM1(&regs) +
					   PT_REGS_PARM2(&regs));
		});
	REQUIRE(id >= 0);
	errno = ENOENT;
	auto result = call_replace_func(a, b);
	REQUIRE(errno == ENOENT);
	REQUIRE(result == a + b);
	REQUIRE(invoke_times == 1);
	SECTION("Revert by id")
	{
		REQUIRE(man.detach_by_id(id) >= 0);
	}
	SECTION("Revert by function address")
	{
		REQUIRE(man.detach_by_func_addr(func_addr) >= 0);
	}
	invoke_times = 0;
	REQUIRE(__bpftime_func_to_replace(a, b) == expected_result);
	REQUIRE(invoke_times == 0);
}

TEST_CASE("Override conflicts with existing listeners")
{
	frida_attach_impl man;
	auto func_addr =
		find_function_addr_by_name("__bpftime_func_to_replace");
	REQUIRE(func_addr != nullptr);
	auto noop = [](const bpftime::pt_regs &) {};
	SECTION("Existing entry listener")
	{
		REQUIRE(man.create_uprobe_at(func_addr, noop) >= 0);
		REQUIRE(man.create_uprobe_override_at(func_addr, noop) ==
			-EEXIST);
	}
	SECTION("Existing return listener")
	{
		REQUIRE(man.create_uretprobe_at(func_addr, noop) >= 0);
		REQUIRE(man.create_uprobe_override_at(func_addr, noop) ==
			-EEXIST);
	}
}

TEST_CASE("Override handler restores the thread return callback on exit")
{
	frida_attach_impl man;
	auto func_addr =
		find_function_addr_by_name("__bpftime_func_to_replace");
	REQUIRE(func_addr != nullptr);
	curr_thread_override_return_callback.reset();
	int id = man.create_uprobe_override_at(
		func_addr, [&](const bpftime::pt_regs &regs) {
			bpftime_set_retval(PT_REGS_PARM1(&regs) +
					   PT_REGS_PARM2(&regs));
			errno = EFAULT;
		});
	REQUIRE(id >= 0);
	errno = ENOENT;
	auto result = call_replace_func(0xabce, 0x1234);
	// Only the return callback is restored. Explicit errno writes propagate.
	REQUIRE(errno == EFAULT);
	REQUIRE(result == 0xabce + 0x1234);
	// A retained per-thread callback would leak the hook into later calls.
	REQUIRE_FALSE(curr_thread_override_return_callback.has_value());
	REQUIRE(man.detach_by_id(id) >= 0);
	REQUIRE_FALSE(curr_thread_override_return_callback.has_value());
}

TEST_CASE("Override return stays per-thread under concurrent hooks")
{
	frida_attach_impl man;
	auto func_addr =
		find_function_addr_by_name("__bpftime_func_to_replace");
	REQUIRE(func_addr != nullptr);
	REQUIRE(man.create_uprobe_override_at(
			func_addr, [](const bpftime::pt_regs &regs) {
				bpftime_set_retval(PT_REGS_PARM1(&regs) +
						   PT_REGS_PARM2(&regs));
			}) >= 0);
	constexpr int THREADS = 4, CALLS = 500;
	std::thread workers[THREADS];
	int mismatches[THREADS] = {};
	for (int t = 0; t < THREADS; ++t) {
		workers[t] = std::thread([t, &mismatches] {
			for (int i = 0; i < CALLS; ++i) {
				uint64_t a = 1000u * t + i, b = 7;
				if (call_replace_func(a, b) != a + b)
					++mismatches[t];
			}
		});
	}
	for (auto &w : workers)
		w.join();
	for (int mismatches_on_thread : mismatches)
		REQUIRE(mismatches_on_thread == 0);
}
