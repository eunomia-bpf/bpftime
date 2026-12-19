#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <functional>
#include <sched.h>
#include <thread>
#include <vector>

using namespace bpftime;
using namespace bpftime::attach::trap;

extern "C" TRAP_TEST_TARGET uint64_t __trap_cp_target(uint64_t a)
{
	asm("");
	return a + 1;
}
#if defined(__riscv) && __riscv_xlen == 64
// Second instruction is a 4-byte addi at addr 2 (mod 4): the leading c.nop
// takes 2 bytes and `norvc` keeps the addi out of compression. Probing that
// addi exercises the three-phase write path under concurrent execution.
extern "C" uint64_t __trap_cp_misaligned4(uint64_t);
asm(".option push\n"
    ".option rvc\n"
    ".balign 4\n"
    ".globl __trap_cp_misaligned4\n"
    ".type __trap_cp_misaligned4, @function\n"
    "__trap_cp_misaligned4:\n"
    "	c.nop\n"
    ".option push\n"
    ".option norvc\n"
    "	addi a0, a0, 1\n"
    ".option pop\n"
    "	ret\n"
    ".size __trap_cp_misaligned4, .-__trap_cp_misaligned4\n"
    ".option pop\n");
#endif

namespace {
// Workers keep invoking call(); the main thread repeatedly arms a fresh entry
// plus return probe via arm() on a manager destroyed at the end of each cycle.
template <typename Call, typename Arm>
void run_arm_disarm_stress(int threads, int cycles, Call &&call, Arm &&arm)
{
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> call_count{ 0 };
	auto workers = trap_spawn_workers(threads, [&](int) {
		while (!stop.load(std::memory_order_relaxed)) {
			volatile uint64_t r = call();
			(void)r;
			call_count.fetch_add(1, std::memory_order_relaxed);
		}
	});
	for (int i = 0; i < cycles; i++) {
		trap_attach_impl man;
		trap_hit_counter hits;
		arm(man, hits);
		for (int spin = 0; spin < 200; spin++) // let hits accumulate
			sched_yield();
	}
	stop.store(true, std::memory_order_relaxed);
	for (auto &t : workers)
		t.join();
	REQUIRE(call_count.load() > 0);
}
} // namespace

// Concurrent arm/disarm of both an entry and a return probe must not crash;
// the return probe covers the trampoline path under the same code patching.
TEST_CASE("Trap backend: concurrent arm/disarm does not crash")
{
	run_arm_disarm_stress(
		4, 200, [] { return __trap_cp_target(42); },
		[](trap_attach_impl &man, trap_hit_counter &hits) {
			REQUIRE(man.create_uprobe_at(
				(void *)&__trap_cp_target,
				std::ref(hits)) >= 0);
			REQUIRE(man.create_uretprobe_at(
				(void *)&__trap_cp_target,
				std::ref(hits)) >= 0);
		});
	REQUIRE(__trap_cp_target(99) == 100);
}

extern "C" TRAP_TEST_TARGET uint64_t __trap_cp_busy_target(uint64_t a)
{
	asm("");
	return a + 2;
}

// Destroying an impl while another thread keeps the engine busy with its own
// attach/detach must still disarm the impl's sites before it is freed.
TEST_CASE("Trap backend: destroy disarms while the engine is busy")
{
	std::atomic<bool> stop{ false };
	auto busy = trap_spawn_workers(1, [&](int) {
		trap_hit_counter other;
		while (!stop.load(std::memory_order_relaxed)) {
			trap_attach_impl man;
			(void)man.create_uprobe_at(
				(void *)&__trap_cp_busy_target, std::ref(other));
		}
	});
	trap_hit_counter hits;
	bool leaked = false;
	for (int i = 0; i < 200 && !leaked; i++) {
		{
			trap_attach_impl man;
			REQUIRE(man.create_uprobe_at((void *)&__trap_cp_target,
						     std::ref(hits)) >= 0);
		}
		const auto before = hits.n.load();
		REQUIRE(__trap_cp_target(1) == 2);
		leaked = hits.n.load() != before;
	}
	stop.store(true, std::memory_order_relaxed);
	for (auto &t : busy)
		t.join();
	REQUIRE_FALSE(leaked);
}

#if defined(__riscv) && __riscv_xlen == 64
TEST_CASE("Trap backend: concurrent three-phase patch (4-byte insn at "
	   "addr % 4 == 2)")
{
	// Probe the addi, not the entry: the entry's 2-byte c.nop would use a
	// single aligned store and never reach the three-phase path.
	auto *probe_addr = (uint8_t *)__trap_cp_misaligned4 + 2;
	REQUIRE(((uintptr_t)probe_addr & 3) == 2);
	// A non-compressed RISC-V insn has its two low bits set; fail loudly if
	// the assembler ever compresses the addi.
	REQUIRE((probe_addr[0] & 0x3) == 0x3);
	REQUIRE(check_probe_target(probe_addr) == std::nullopt);
	const uint64_t splits_before = split_write_count();
	constexpr int N_THREADS = 4, N_CYCLES = 200;
	std::atomic<bool> stop{ false }, bad_result{ false };
	std::atomic<uint64_t> call_count{ 0 };
	std::atomic<int> ready{ 0 };
	std::atomic<uint64_t> worker_hits[N_THREADS]{};
	// Catch2 assertions are not thread safe: workers only record, checks run
	// after the join.
	auto workers = trap_spawn_workers(N_THREADS, [&](int i) {
		ready.fetch_add(1);
		while (!stop.load(std::memory_order_relaxed)) {
			if (__trap_cp_misaligned4(42 + i) != (uint64_t)(43 + i))
				bad_result.store(true, std::memory_order_relaxed);
			call_count.fetch_add(1, std::memory_order_relaxed);
		}
	});
	while (ready.load() != N_THREADS)
		sched_yield();
	trap_hit_counter hits;
	for (int i = 0; i < N_CYCLES; i++) {
		trap_attach_impl man;
		REQUIRE(man.create_uprobe_at(
				(void *)probe_addr,
				[&](const pt_regs &) {
					uint64_t argument = 0;
					if (bpftime_trap_get_func_arg(
						    0, 0, &argument, 0, 0) ==
						    0 &&
					    argument >= 42 &&
					    argument < 42 + N_THREADS)
						worker_hits[argument - 42].fetch_add(
							1, std::memory_order_relaxed);
					else
						bad_result.store(true,
								 std::memory_order_relaxed);
					hits(argument);
				}) >= 0);
		for (int spin = 0; spin < 200; spin++)
			sched_yield();
	}
	stop.store(true, std::memory_order_relaxed);
	for (auto &t : workers)
		t.join();
	REQUIRE(call_count.load() > 0);
	REQUIRE_FALSE(bad_result.load());
	// Every cycle arms and disarms once, so the three-phase protocol ran.
	REQUIRE(split_write_count() == splits_before + 2 * N_CYCLES);
	INFO("split writes=" << split_write_count() - splits_before
			     << " hits=" << hits.n.load()
			     << " calls=" << call_count.load());
	REQUIRE(hits.n.load() > 0);
	for (const auto &count : worker_hits)
		REQUIRE(count.load() > 0);
	REQUIRE(__trap_cp_misaligned4(99) == 100);
}
#endif
