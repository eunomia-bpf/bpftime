#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

extern "C" TRAP_TEST_TARGET int __trap_throw_target(int x)
{
	asm("");
	return x + 1;
}
using namespace bpftime;
using namespace bpftime::attach::trap;
using namespace bpftime::attach;
using bpftime::attach::frida_callback;

// Wraps malloc so the probe sits on our symbol, not libc's.
extern "C" TRAP_TEST_TARGET void *__trap_ss_alloc(size_t n)
{
	asm("");
	return malloc(n);
}
extern "C" TRAP_TEST_TARGET void __trap_ss_free_wrap(void *p)
{
	asm("");
	free(p);
}
static void attach_alloc_probes(trap_attach_impl &man,
				trap_hit_counter &entry,
				trap_hit_counter &exit_cb)
{
	REQUIRE(man.create_uprobe_at((void *)&__trap_ss_alloc,
				     frida_callback(entry)) >= 0);
	REQUIRE(man.create_uretprobe_at((void *)&__trap_ss_alloc,
				       frida_callback(exit_cb)) >= 0);
}

TEST_CASE("Trap backend: handler signal-safety under allocator stress")
{
	trap_attach_impl man;
	trap_hit_counter uprobe_hits, uretprobe_hits;
	std::atomic<bool> stop{ false };
	attach_alloc_probes(man, uprobe_hits, uretprobe_hits);
	auto threads = trap_spawn_workers(4, [&](int) {
		while (!stop.load(std::memory_order_relaxed)) {
			void *p = __trap_ss_alloc(64);
			__trap_ss_free_wrap(p);
		}
	});
	// Exercise the first allocation-free state acquisition on each thread.
	std::this_thread::sleep_for(std::chrono::milliseconds(500));
	stop.store(true, std::memory_order_relaxed);
	for (auto &t : threads)
		t.join();
	REQUIRE(uprobe_hits.n.load() > 0);
	REQUIRE(uprobe_hits.n.load() == uretprobe_hits.n.load());
}

TEST_CASE("Trap backend: new threads get uret stacks without deadlock")
{
	const auto exhausted_before = thread_slot_exhaustion_count();
	trap_attach_impl man;
	trap_hit_counter hits;
	// Both entry and return probes bump the same counter.
	attach_alloc_probes(man, hits, hits);
	// Waves of short-lived threads each lazily acquire a uret stack on the
	// first hit; beyond 1024 threads also prove idle slots return to the pool.
	for (int wave = 0; wave < 160; wave++) {
		auto batch = trap_spawn_workers(8, [&](int) {
			for (int j = 0; j < 2; j++) {
				void *p = __trap_ss_alloc(32);
				__trap_ss_free_wrap(p);
			}
		});
		for (auto &t : batch)
			t.join();
	}
	REQUIRE(hits.n.load() == 160 * 8 * 2 * 2);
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
	// The handler records the negative return, keeps the process alive, and
	// resumes the probed function normally.
	REQUIRE(__trap_throw_target(41) == 42);
	REQUIRE(trap_callback_exception_count() == before + 1);
}

TEST_CASE("Trap backend: a normal probe callback does not count an exception")
{
	trap_attach_impl man;
	const uint64_t before = trap_callback_exception_count();
	trap_hit_counter hits;
	REQUIRE(man.create_uprobe_at((void *)&__trap_throw_target,
				     frida_callback(hits)) >= 0);
	REQUIRE(__trap_throw_target(7) == 8);
	REQUIRE(hits.n.load() == 1);
	REQUIRE(trap_callback_exception_count() == before);
}
