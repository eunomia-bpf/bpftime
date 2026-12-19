// Shared helpers for the trap backend tests
#ifndef _BPFTIME_TRAP_TEST_COMMON_HPP
#define _BPFTIME_TRAP_TEST_COMMON_HPP
#include <atomic>
#include <thread>
#include <utility>
#include <vector>
// Functions that receive probes must stay a single, out-of-line copy: with
// -O2 GCC otherwise emits constprop/isra clones and calls those instead of
// the symbol the probe was placed on.
#if defined(__GNUC__) && !defined(__clang__)
#define TRAP_TEST_TARGET __attribute__((noinline, noclone, used))
#else
#define TRAP_TEST_TARGET __attribute__((noinline, used))
#endif
// Thread-safe probe hit counter; usable as any uprobe/uretprobe callback.
struct trap_hit_counter {
	std::atomic<unsigned long long> n{ 0 };
	template <class Regs> void operator()(const Regs &)
	{
		n.fetch_add(1, std::memory_order_relaxed);
	}
};
// Spawn n worker threads, each running body(worker_index); the caller joins.
template <typename F>
inline std::vector<std::thread> trap_spawn_workers(int n, F &&body)
{
	std::vector<std::thread> threads;
	threads.reserve(n);
	for (int i = 0; i < n; ++i)
		threads.emplace_back(std::forward<F>(body), i);
	return threads;
}
#endif
