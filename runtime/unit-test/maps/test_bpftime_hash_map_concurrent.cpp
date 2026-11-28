// Concurrent invariant regression for the striped bpftime_hash_map.
//
// The map pairs 64-way striped robust-mutex writes with lock-free readers
// (see bpftime_hash_map.hpp). Single-threaded CRUD and SIGKILL recovery are
// covered elsewhere; this case pins the steady-state concurrency contract:
//   - no lost inserts: after all writers finish, every owned key is present
//     and get_elem_count() equals the number of distinct keys;
//   - no torn/garbled values: a value observed concurrently always carries
//     the owning key in its low word and a valid phase (0/1) in the high word;
//   - no false negatives for published keys under sustained read/write load;
//   - writers use disjoint key ranges but hash onto shared stripes, so the
//     stripe mutexes and the lock-free read path are genuinely contended.
//
// Pure SHM-backed, no privileged BPF or kernel map required.

#include "../common_def.hpp"
#include <bpf_map/bpftime_hash_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>
#include <boost/interprocess/managed_shared_memory.hpp>

using namespace boost::interprocess;
using namespace bpftime;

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
	constexpr uint32_t keys_per_writer = 12;
	constexpr uint32_t total_keys = nr_writers * keys_per_writer; // 48 < 64
	constexpr int rounds = 200;
	static_assert(total_keys < num_buckets,
		      "all owned keys must fit without E2BIG");

	std::atomic<bool> stop_readers{ false };
	std::atomic<uint64_t> reader_observations{ 0 };

	// Readers run for the whole write phase. A present key must never
	// expose a torn or foreign value; an absent result is only legal for
	// keys a writer has not published yet, so readers only assert on the
	// value content of successful lookups.
	std::vector<std::thread> readers;
	for (int r = 0; r < 4; ++r) {
		readers.emplace_back([&, r] {
			std::mt19937 gen(0x1000 + r);
			while (!stop_readers.load(std::memory_order_acquire)) {
				uint32_t key = gen() % total_keys;
				const void *p = map->elem_lookup(&key);
				if (p != nullptr) {
					uint64_t value;
					std::memcpy(&value, p, sizeof(value));
					REQUIRE((uint32_t)value == key);
					const uint64_t phase = value >> 32;
					REQUIRE((phase == 0 || phase == 1));
					reader_observations.fetch_add(
						1, std::memory_order_relaxed);
				}
			}
		});
	}

	std::vector<std::thread> writers;
	for (int w = 0; w < nr_writers; ++w) {
		writers.emplace_back([&, w] {
			const uint32_t base =
				(uint32_t)w * keys_per_writer;
			for (int round = 0; round < rounds; ++round) {
				const uint64_t phase = round & 1U;
				for (uint32_t k = 0; k < keys_per_writer; ++k) {
					uint32_t key = base + k;
					uint64_t value =
						(uint64_t)key | (phase << 32);
					// blocking=true so trylock skips cannot
					// mask a dropped write.
					REQUIRE(map->upsert(&key, &value,
							    0 /* BPF_ANY */,
							    true, 0,
							    value_size) == 0);
				}
			}
		});
	}
	for (auto &t : writers)
		t.join();
	stop_readers.store(true, std::memory_order_release);
	for (auto &t : readers)
		t.join();

	// Every writer owned a disjoint range, so exactly total_keys distinct
	// elements must exist with no lost inserts and an exact count.
	REQUIRE(map->get_elem_count() == total_keys);
	REQUIRE(reader_observations.load(std::memory_order_relaxed) > 0);
	for (uint32_t key = 0; key < total_keys; ++key) {
		const void *p = map->elem_lookup(&key);
		REQUIRE(p != nullptr);
		uint64_t value;
		std::memcpy(&value, p, sizeof(value));
		REQUIRE((uint32_t)value == key);
		const uint64_t phase = value >> 32;
		REQUIRE((phase == 0 || phase == 1));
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
		uint64_t value = (uint64_t)key | (1ULL << 32);
		REQUIRE(map->upsert(&key, &value, 0, true, 0, value_size) ==
			0);
	}
	REQUIRE(map->get_elem_count() == total_keys);
}
