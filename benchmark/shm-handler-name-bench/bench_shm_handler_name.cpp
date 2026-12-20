// SPDX-License-Identifier: MIT
// Name-storage A/B plus long-name spill-pool stress. The ctor/dtor section
// builds on master (boost SHM strings) and this branch (fixed inline char[N]);
// the pool section is discarded where the spill pool does not exist.
#include "bpftime_shm_internal.hpp"
#include "handler/map_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>
using bpftime::bpf_map_handler;
using bpftime::bpf_perf_event_handler;
using bpftime::handler_manager;
using boost::interprocess::create_only;
using boost::interprocess::managed_shared_memory;
using boost::interprocess::shared_memory_object;

namespace {
// Mirrors BPFTIME_LONG_NAME_SLOTS (32); kept local so the harness also
// compiles on master, which has no long-name pool.
constexpr int kSpillSlots = 32;
constexpr int kHandlers = 4000, kRounds = 9, kIters = 20000, kNameLen = 200;
using ns = std::chrono::duration<double, std::nano>;

template <class H, class Make>
void ctor_dtor(const char *label, managed_shared_memory &seg, Make make)
{
	double ctor[kRounds], dtor[kRounds];
	for (int r = 0; r < kRounds; ++r) {
		std::vector<H> hs;
		hs.reserve(kHandlers);
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < kHandlers; ++i)
			hs.emplace_back(make(i));
		auto t1 = std::chrono::steady_clock::now();
		hs.clear();
		auto t2 = std::chrono::steady_clock::now();
		ctor[r] = ns(t1 - t0).count();
		dtor[r] = ns(t2 - t1).count();
	}
	std::sort(ctor, ctor + kRounds);
	std::sort(dtor, dtor + kRounds);
	std::printf("RESULT %-7s construct=%8.2f ns/op  destruct=%8.2f ns/op\n",
		    label, ctor[kRounds / 2] / kHandlers,
		    dtor[kRounds / 2] / kHandlers);
}

template <class M>
concept has_spill_pool = requires(M m, int i) {
	m.store_long_name(static_cast<const char *>(nullptr));
	m.release_long_name(i);
	m.get_long_name(i);
};


// Matched store/read/release under contention. A pool cell is only safe to
// read while its owning handler keeps it claimed, so each writer verifies the
// exact payload of the cell it itself owns before releasing it. With several
// writers contending on the same fixed cells this exercises the lock-free
// claim, publication and reuse path exactly and cannot produce a torn-read
// false positive. Dedicated readers concurrently observe ready cells through
// the acquire gate, the lock-free cross-thread read the attach path performs
// while a handler keeps the slot pinned.
template <class M>
void spill_stress(const char *label, M &mgr, int writers, int readers,
		  int slots)
{
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> mismatch{ 0 }, reads{ 0 }, stored{ 0 };
	auto writer = [&](int tid) {
		char name[kNameLen];
		std::fill(name, name + kNameLen - 1, char('a' + tid));
		name[kNameLen - 1] = '\0';
		for (int i = 0; i < kIters; ++i) {
			int idx = mgr.store_long_name(name);
			if (idx < 0) { // Pool briefly full: retry, no leak.
				std::this_thread::yield();
				--i;
				continue;
			}
			const char *got = mgr.get_long_name(idx);
			if (!got || std::string_view(got) !=
					   std::string_view(name, kNameLen - 1))
				++mismatch;
			mgr.release_long_name(idx);
			++stored;
		}
	};
	auto reader = [&]() {
		while (!stop.load(std::memory_order_acquire))
			for (std::size_t i = 0;
			     i < static_cast<std::size_t>(slots); ++i)
				if (mgr.get_long_name(static_cast<int>(i)))
					++reads;
	};
	std::vector<std::thread> ts;
	auto t0 = std::chrono::steady_clock::now();
	for (int t = 0; t < readers; ++t)
		ts.emplace_back(reader);
	for (int t = 0; t < writers; ++t)
		ts.emplace_back(writer, t);
	for (size_t t = readers; t < ts.size(); ++t)
		ts[t].join();
	stop.store(true, std::memory_order_release);
	for (auto &t : ts)
		if (t.joinable())
			t.join();
	std::printf("RESULT %-7s spill store/release=%8.2f ns/op  stores=%llu"
		    "  reads=%llu  mismatches=%llu\n",
		    label,
		    ns(std::chrono::steady_clock::now() - t0).count() /
			    stored.load(),
		    (unsigned long long)stored.load(),
		    (unsigned long long)reads.load(),
		    (unsigned long long)mismatch.load());
}
} // namespace

int main()
{
	const char *name = "bpftime-shm-handler-name-bench";
	(void)setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1);
	shared_memory_object::remove(name);
	managed_shared_memory seg(create_only, name, 16u * 1024 * 1024);
	bpftime::bpf_map_attr attr{};
	const char *module = "/opt/training/site-packages/native/libtarget.so";
	ctor_dtor<bpf_map_handler>("map", seg, [&](int i) {
		return bpf_map_handler(i, "benchmark-map-handler-name", seg,
				       attr);
	});
	ctor_dtor<bpf_perf_event_handler>("uprobe", seg, [&](int) {
		return bpf_perf_event_handler(false, 0, getpid(), module, 0,
					      seg);
	});
	if constexpr (has_spill_pool<handler_manager>) {
		auto *mgr = seg.construct<handler_manager>("bench-mgr")(
			seg, 4096);
		spill_stress("1thr", *mgr, 1, 1, kSpillSlots);
		spill_stress("4thr", *mgr, 4, 4, kSpillSlots);
		seg.destroy_ptr(mgr);
	}
	shared_memory_object::remove(name);
}
