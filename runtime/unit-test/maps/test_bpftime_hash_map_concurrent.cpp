// Concurrent invariant regression for the striped bpftime_hash_map.
//
// The map pairs 64-way striped robust-mutex writes with lock-free readers
// (see fix_hash_map.hpp). Single-threaded CRUD and SIGKILL recovery are
// covered elsewhere; this case pins the steady-state concurrency contract:
//   - no lost inserts: after all writers finish, every owned key is present
//     and get_elem_count() equals the number of distinct keys;
//   - no torn/garbled values: a value observed concurrently must match one
//     of the two full 64-bit phase encodings for its owning key, including
//     the high word (see encode());
//   - writers use disjoint key ranges but hash onto shared stripes, so the
//     stripe mutexes and the lock-free read path are genuinely contended.
//
// Scope note (kept narrow on purpose): concurrent readers only validate the
// content of successful lookups; a null lookup while a writer has not yet
// published a key is legal and is not counted as a false negative. Absence of
// false negatives for published keys is established exhaustively on the test
// thread after every writer has joined.
//
// Pure SHM-backed, no privileged BPF or kernel map required.

#include "../common_def.hpp"
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>
#include <boost/interprocess/managed_shared_memory.hpp>

using namespace boost::interprocess;
using namespace bpftime;

namespace
{
// Two phase encodings whose low *and* high words both differ. A torn
// half-word read between phases (e.g. a phase-0 low word paired with a
// phase-1 high word) matches neither encoding, so the reader checks below
// can catch it instead of accepting it as a legal value.
constexpr uint32_t kLowMix = 0x9E3779B9u;
constexpr uint32_t kHiMagic0 = 0x0BAD0000u;
constexpr uint32_t kHiMagic1 = 0xF00D0000u;

inline uint64_t encode_value(uint32_t key, uint64_t phase)
{
	const uint32_t lo = phase ? (key ^ kLowMix) : key;
	const uint32_t hi = (phase ? kHiMagic1 : kHiMagic0) |
		(key & 0xFFFFu);
	return (uint64_t)hi << 32 | lo;
}

inline bool value_matches_key(uint64_t value, uint32_t key)
{
	return value == encode_value(key, 0) ||
		value == encode_value(key, 1);
}
} // namespace

TEST_CASE("striped hash map keeps count and value invariants under "
	  "concurrent writers and lock-free readers",
	  "[bpftime_hash_map][concurrent]")
{
	const std::string name =
		"bpftime_hmap_concurrent_" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	managed_shared_memory segment(create_only, name.c_str(), 1 << 20);

	constexpr uint32_t num_buckets = 64;
	constexpr uint32_t key_size = sizeof(uint32_t);
	constexpr uint32_t value_size = sizeof(uint64_t);
	auto *map = segment.construct<bpftime_hash_map>(
		"hmap")(segment, num_buckets, key_size, value_size);

	constexpr int nr_writers = 4;
	constexpr int nr_readers = 4;
	constexpr uint32_t keys_per_writer = 12;
	constexpr uint32_t total_keys = nr_writers * keys_per_writer; // 48 < 64
	constexpr int rounds = 200;
	constexpr uint64_t final_phase = (rounds - 1) & 1U;
	static_assert(total_keys < num_buckets,
		      "all owned keys must fit without E2BIG");

	// Start barrier: every worker parks here, then the test thread releases
	// them together so the observation window covers the whole write phase
	// and reader counts do not depend on thread scheduling.
	std::atomic<int> threads_ready{ 0 };
	std::atomic<bool> start{ false };
	std::atomic<bool> stop_readers{ false };
	auto wait_to_start = [&] {
		threads_ready.fetch_add(1, std::memory_order_acq_rel);
		while (!start.load(std::memory_order_acquire))
			std::this_thread::yield();
	};

	// Catch2 assertion macros are not safe to invoke from worker threads.
	// Threads accumulate specific failure counters; the test thread turns
	// them into REQUIRE checks only after every thread has joined.
	std::atomic<uint64_t> reader_torn_values{ 0 };
	std::atomic<uint64_t> reader_observations{ 0 };
	std::atomic<uint64_t> writer_upsert_failures{ 0 };

	std::vector<std::thread> readers;
	for (int r = 0; r < nr_readers; ++r) {
		readers.emplace_back([&, r] {
			wait_to_start();
			std::mt19937 gen(0x1000 + r);
			while (!stop_readers.load(std::memory_order_acquire)) {
				uint32_t key = gen() % total_keys;
				const void *p = map->elem_lookup(&key);
				if (p != nullptr) {
					uint64_t value;
					std::memcpy(&value, p, sizeof(value));
					if (!value_matches_key(value, key))
						reader_torn_values.fetch_add(
							1,
							std::memory_order_relaxed);
					reader_observations.fetch_add(
						1, std::memory_order_relaxed);
				}
			}
		});
	}

	std::vector<std::thread> writers;
	for (int w = 0; w < nr_writers; ++w) {
		writers.emplace_back([&, w] {
			wait_to_start();
			const uint32_t base =
				(uint32_t)w * keys_per_writer;
			for (int round = 0; round < rounds; ++round) {
				const uint64_t phase = round & 1U;
				for (uint32_t k = 0; k < keys_per_writer; ++k) {
					uint32_t key = base + k;
					uint64_t value = encode_value(key, phase);
					// blocking=true so trylock skips
					// cannot mask a dropped write.
					if (map->upsert(&key, &value,
							0 /* BPF_ANY */,
							true, 0,
							value_size) != 0)
						writer_upsert_failures.fetch_add(
							1,
							std::memory_order_relaxed);
				}
			}
		});
	}

	// Release every worker only once all eight have parked.
	while (threads_ready.load(std::memory_order_acquire) <
	       nr_writers + nr_readers)
		std::this_thread::yield();
	start.store(true, std::memory_order_release);

	for (auto &t : writers)
		t.join();
	stop_readers.store(true, std::memory_order_release);
	for (auto &t : readers)
		t.join();

	// All assertions below run on the test thread.
	REQUIRE(writer_upsert_failures.load(std::memory_order_relaxed) == 0);
	REQUIRE(reader_torn_values.load(std::memory_order_relaxed) == 0);
	// With the start barrier every reader observed the contended window.
	REQUIRE(reader_observations.load(std::memory_order_relaxed) > 0);

	// Every writer owned a disjoint range, so exactly total_keys distinct
	// elements must exist with no lost inserts and an exact count.
	REQUIRE(map->get_elem_count() == total_keys);
	for (uint32_t key = 0; key < total_keys; ++key) {
		const void *p = map->elem_lookup(&key);
		REQUIRE(p != nullptr);
		uint64_t value;
		std::memcpy(&value, p, sizeof(value));
		// The last writer round leaves the final phase encoding.
		REQUIRE(value == encode_value(key, final_phase));
	}

	// Erasing every key once must drive the count back to zero with no
	// double-free or stale slot, after which lookups all miss.
	for (uint32_t key = 0; key < total_keys; ++key)
		REQUIRE(map->erase(&key, nullptr, true) == 0);
	REQUIRE(map->get_elem_count() == 0);
	for (uint32_t key = 0; key < total_keys; ++key)
		REQUIRE(map->elem_lookup(&key) == nullptr);

	// Recycled slots must be reusable: refill to the same capacity.
	for (uint32_t key = 0; key < total_keys; ++key) {
		uint64_t value = encode_value(key, 1);
		REQUIRE(map->upsert(&key, &value, 0, true, 0, value_size) ==
			0);
	}
	REQUIRE(map->get_elem_count() == total_keys);
}

TEST_CASE("non-blocking striped hash map absorbs brief stripe contention",
	  "[bpftime_hash_map][concurrent]")
{
	const std::string name =
		"bpftime_hmap_nonblock_" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	managed_shared_memory segment(create_only, name.c_str(), 1 << 20);
	auto *map = segment.construct<bpftime_hash_map>(
		"hmap")(segment, 4, sizeof(uint64_t), sizeof(uint64_t));

	// Two threads avoid oversubscribing 2-vCPU CI runners while contending
	// on the same key/stripe on every call (single-shot trylock drops ~48%;
	// 16 bounded non-blocking retries drop <1%).
	constexpr int nr_threads = 2;
	constexpr int ops_per_thread = 2000;
	std::atomic<int> ready{ 0 };
	std::atomic<bool> go{ false };
	std::atomic<uint64_t> ebusy_drops{ 0 };
	std::vector<std::thread> workers;
	for (int t = 0; t < nr_threads; ++t) {
		workers.emplace_back([&, t] {
			ready.fetch_add(1, std::memory_order_acq_rel);
			while (!go.load(std::memory_order_acquire))
				std::this_thread::yield();
			const uint64_t key = 1;
			for (int i = 0; i < ops_per_thread; ++i) {
				uint64_t val = (uint64_t)t * ops_per_thread + i;
				if (map->upsert(&key, &val, 0, false, 0, sizeof(val)) != 0)
					ebusy_drops.fetch_add(1, std::memory_order_relaxed);
			}
		});
	}
	while (ready.load(std::memory_order_acquire) < nr_threads)
		std::this_thread::yield();
	go.store(true, std::memory_order_release);
	for (auto &w : workers)
		w.join();

	// The drop rate depends on how the runner schedules the two threads:
	// 0.14% on a 234-core x86_64 host, 7.5% (299 of 4000) on a 2-vCPU
	// arm64 CI runner. A quarter of all operations still separates the
	// bounded retries from the ~48% a single-shot trylock drops.
	REQUIRE(ebusy_drops.load(std::memory_order_relaxed) <
		nr_threads * ops_per_thread / 4);
}
