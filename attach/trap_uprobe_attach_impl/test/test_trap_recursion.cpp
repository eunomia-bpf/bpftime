#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <thread>
#include <vector>

using namespace bpftime;
using namespace bpftime::attach::trap;
using bpftime::attach::frida_callback;

extern "C" TRAP_TEST_TARGET uint64_t __trap_reent_target(uint64_t a)
{
	asm("");
	return a + 5;
}
// A callback that calls the probed function must not recurse into the probe
// forever; nested hits run the original code without callbacks.
TEST_CASE("Trap backend: callbacks may call the probed function")
{
	trap_attach_impl man;
	trap_hit_counter hits;
	uint64_t nested_result = 0;
	auto reentrant_cb = [&](const pt_regs &regs) {
		hits(regs);
		nested_result = __trap_reent_target(
			PT_REGS_PARM1(&regs) * 10);
	};
	REQUIRE(man.create_uprobe_at(
			(void *)&__trap_reent_target,
			frida_callback(reentrant_cb)) >= 0);
	REQUIRE(__trap_reent_target(1) == 6);
	REQUIRE(hits.n.load() == 1);
	REQUIRE(nested_result == 15);
}
// Probing malloc exercises async-signal-safety: the callback allocates, new
// threads hit the probe for the first time, and nested handler allocations
// must not deadlock.
TEST_CASE("Trap backend: probing malloc from several threads")
{
	void *malloc_addr = dlsym(RTLD_DEFAULT, "malloc");
	REQUIRE(malloc_addr != nullptr);
	trap_attach_impl man;
	std::atomic<uint64_t> hits{ 0 }, rets{ 0 };
	auto malloc_entry_cb = [&](const pt_regs &regs) {
		hits.fetch_add(PT_REGS_PARM1(&regs) == 12345 ? 1 : 0,
			       std::memory_order_relaxed);
		void *p = malloc(64); // re-enters malloc inside the callback
		free(p);
	};
	int id = man.create_uprobe_at(malloc_addr,
				       frida_callback(malloc_entry_cb));
	if (id < 0) {
		// Some libc builds start malloc with an instruction this
		// backend refuses to relocate; that is a supported outcome.
		WARN("malloc could not be probed on this platform");
		return;
	}
	auto malloc_return_cb = [&](const pt_regs &regs) {
		if (PT_REGS_RC(&regs) != 0)
			rets.fetch_add(1, std::memory_order_relaxed);
	};
	int rid = man.create_uretprobe_at(malloc_addr,
					  frida_callback(malloc_return_cb));
	REQUIRE(rid >= 0);
	auto threads = trap_spawn_workers(4, [&](int) {
		for (int i = 0; i < 1000; i++) {
			void *p = malloc(12345);
			REQUIRE(p != nullptr);
			free(p);
		}
	});
	for (auto &th : threads)
		th.join();
	REQUIRE(hits.load() >= 4000);
	REQUIRE(rets.load() >= 4000);
	REQUIRE(man.detach_by_id(id) == 0);
	REQUIRE(man.detach_by_id(rid) == 0);
	void *p = malloc(12345);
	REQUIRE(p != nullptr);
	free(p);
}
