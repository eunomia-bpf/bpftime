#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <thread>
#include <vector>

extern "C" TRAP_TEST_TARGET int __trap_throw_target(int x)
{
	asm("");
	return x + 1;
}

using namespace bpftime;
using namespace bpftime::attach::trap;

// Wraps malloc so the probe sits on our symbol, not libc's.
extern "C" TRAP_TEST_TARGET void *__trap_ss_alloc(size_t n)
{
	asm("");
	void *p = malloc(n);
	asm("");
	return p;
}

extern "C" TRAP_TEST_TARGET void __trap_ss_free_wrap(void *p)
{
	asm("");
	free(p);
	asm("");
}

TEST_CASE("Trap backend: handler signal-safety under allocator stress")
{
	trap_attach_impl man;
	std::atomic<int> uprobe_hits{ 0 };
	std::atomic<int> uretprobe_hits{ 0 };
	std::atomic<bool> stop{ false };

	REQUIRE(man.create_uprobe_at(
			(void *)&__trap_ss_alloc,
			[&](const pt_regs &) {
				uprobe_hits.fetch_add(1,
						     std::memory_order_relaxed);
			}) >= 0);
	REQUIRE(man.create_uretprobe_at(
			(void *)&__trap_ss_alloc,
			[&](const pt_regs &) {
				uretprobe_hits.fetch_add(
					1, std::memory_order_relaxed);
			}) >= 0);

	constexpr int N_THREADS = 4;
	std::vector<std::thread> threads;
	for (int i = 0; i < N_THREADS; i++) {
		threads.emplace_back([&] {
			while (!stop.load(std::memory_order_relaxed)) {
				void *p = __trap_ss_alloc(64);
				__trap_ss_free_wrap(p);
			}
		});
	}

	// Exercise the first allocation-free state acquisition on each thread.
	std::this_thread::sleep_for(std::chrono::milliseconds(500));
	stop.store(true, std::memory_order_relaxed);

	for (auto &t : threads)
		t.join();

	REQUIRE(uprobe_hits.load() > 0);
	REQUIRE(uretprobe_hits.load() > 0);
	REQUIRE(uprobe_hits.load() == uretprobe_hits.load());
}

TEST_CASE("Trap backend: new threads get uret stacks without deadlock")
{
	const auto exhausted_before = thread_slot_exhaustion_count();
	trap_attach_impl man;
	std::atomic<int> hits{ 0 };
	std::atomic<bool> stop{ false };

	REQUIRE(man.create_uprobe_at(
			(void *)&__trap_ss_alloc,
			[&](const pt_regs &) {
				hits.fetch_add(1, std::memory_order_relaxed);
			}) >= 0);
	REQUIRE(man.create_uretprobe_at(
			(void *)&__trap_ss_alloc,
			[&](const pt_regs &) {
				hits.fetch_add(1, std::memory_order_relaxed);
			}) >= 0);

	// Spawn waves of short-lived threads, each of which must lazily
	// acquire its uret stack on the very first probe hit. More than 1024
	// threads also prove that idle slots are returned to the bounded pool.
	for (int wave = 0; wave < 160; wave++) {
		std::vector<std::thread> batch;
		for (int i = 0; i < 8; i++) {
			batch.emplace_back([&] {
				for (int j = 0; j < 2; j++) {
					void *p = __trap_ss_alloc(32);
					__trap_ss_free_wrap(p);
				}
			});
		}
		for (auto &t : batch)
			t.join();
	}

	REQUIRE(hits.load() == 160 * 8 * 2 * 2);
	REQUIRE(thread_slot_exhaustion_count() == exhausted_before);
}

TEST_CASE("Trap backend: a failing probe callback is contained and counted")
{
	trap_attach_impl man;
	const uint64_t before = trap_callback_exception_count();

	REQUIRE(man.attach_at_with_ebpf_callback(
			(void *)&__trap_throw_target,
			ebpf_callback_args{
				.ebpf_cb =
					[](void *, size_t, uint64_t *) -> int {
						return -EIO;
					},
				.attach_type = ATTACH_UPROBE,
			}) >= 0);

	// The SIGTRAP handler must record the negative error return, keep the
	// process alive, and resume the probed function normally.
	REQUIRE(__trap_throw_target(41) == 42);
	REQUIRE(trap_callback_exception_count() == before + 1);
}

TEST_CASE("Trap backend: a normal probe callback does not count an exception")
{
	trap_attach_impl man;
	const uint64_t before = trap_callback_exception_count();
	std::atomic<int> hits{ 0 };

	REQUIRE(man.create_uprobe_at((void *)&__trap_throw_target,
				      [&](const pt_regs &) {
					      hits.fetch_add(
						      1, std::memory_order_relaxed);
				      }) >= 0);

	REQUIRE(__trap_throw_target(7) == 8);
	REQUIRE(hits.load() == 1);
	REQUIRE(trap_callback_exception_count() == before);
}
