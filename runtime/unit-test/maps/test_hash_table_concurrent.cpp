// Concurrent invariant regression for the striped hash_table.
//
// The map pairs 64-way striped robust-mutex writes with lock-free readers
// (see map_handler.cpp). Single-threaded CRUD is delegated to the upstream
// kernel test_maps test_hashmap; the SIGKILL/dead-owner stripe recovery case
// lives at the bottom of this file. This case pins the steady-state
// concurrency contract:
//   - no lost inserts: after all writers finish, every owned key is present
//     and the count equals the number of distinct keys;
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
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <linux/bpf.h>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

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
	  "[hash_table][concurrent]")
{
	test_global_shm holder("bpftime_hmap_concurrent_");
	

	constexpr uint32_t num_buckets = 64;
	constexpr uint32_t key_size = sizeof(uint32_t);
	constexpr uint32_t value_size = sizeof(uint64_t);
	const int map=bpftime_maps_create(7,"map",{.type=int(1),.key_size=uint32_t(key_size),.value_size=uint32_t(value_size),.max_ents=uint32_t(num_buckets),.flags=0}); REQUIRE(map==7);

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
				const void *p = bpftime_map_lookup_elem_with_origin(map, &key, false);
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
					if (bpftime_map_update_elem_with_origin(map, &key, &value, 0, true) != 0)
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
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == total_keys);
	for (uint32_t key = 0; key < total_keys; ++key) {
		const void *p = bpftime_map_lookup_elem_with_origin(map, &key, false);
		REQUIRE(p != nullptr);
		uint64_t value;
		std::memcpy(&value, p, sizeof(value));
		// The last writer round leaves the final phase encoding.
		REQUIRE(value == encode_value(key, final_phase));
	}

	// Parallel erases must leave no stale slot or incorrect count.
	std::atomic<int> erase_failures{ 0 };
	writers.clear();
	for (int w = 0; w < nr_writers; ++w)
		writers.emplace_back([&, w] {
			for (uint32_t key = w; key < total_keys; key += nr_writers)
				if (bpftime_map_delete_elem_with_origin(map, &key, false) != 0)
					erase_failures.fetch_add(1, std::memory_order_relaxed);
		});
	for (auto &t : writers)
		t.join();
	REQUIRE(erase_failures.load(std::memory_order_relaxed) == 0);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 0);
	for (uint32_t key = 0; key < total_keys; ++key)
		REQUIRE(bpftime_map_lookup_elem_with_origin(map, &key, false) == nullptr);

	// Recycled slots must be reusable: refill to the same capacity.
	for (uint32_t key = 0; key < total_keys; ++key) {
		uint64_t value = encode_value(key, 1);
		REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &value, 0, true) ==
			0);
	}
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == total_keys);
}

TEST_CASE("non-blocking striped hash map preserves successful writes under contention",
	  "[hash_table][concurrent]")
{
	test_global_shm holder("bpftime_hmap_nonblock_");

	const int map = bpftime_maps_create(
		7, "map", { .type = BPF_MAP_TYPE_HASH,
			    .key_size = sizeof(uint64_t),
			    .value_size = sizeof(uint64_t),
			    .max_ents = 1 });
	REQUIRE(map == 7);

	// One bucket puts the key on stripe zero. Hold it through the entire
	// retry budget so this update must return busy without inserting.
	const uint64_t key = 1;
	auto update = [&](uint64_t value) {
		return bpftime_map_update_elem_with_origin(map, &key, &value,
							   BPF_ANY, false);
	};
	const auto *stripe = bpftime_map_lock(map, 0);
	REQUIRE(stripe != nullptr);
	REQUIRE(bpftime_shm_lock_try_acquire(stripe));
	const auto rc = update(0);
	bpftime_shm_lock_release(stripe);
	REQUIRE(rc == -EBUSY);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 0);

	// A preempted stripe owner can outlast every retry of its peer.
	// Track successful writes per thread instead of assuming a drop rate.
	constexpr int nr_threads = 2;
	constexpr int ops_per_thread = 2000;
	std::atomic<int> ready{ 0 };
	std::atomic<bool> go{ false };
	uint64_t last_written[nr_threads]{};
	std::atomic<int64_t> unexpected_error{ 0 };
	std::vector<std::thread> workers;
	for (int t = 0; t < nr_threads; ++t) {
		workers.emplace_back([&, t] {
			ready.fetch_add(1, std::memory_order_acq_rel);
			while (!go.load(std::memory_order_acquire))
				std::this_thread::yield();
			for (int i = 0; i < ops_per_thread; ++i) {
				const uint64_t value = encode_value(i, t);
				const auto result = update(value);
				if (result == 0)
					last_written[t] = value;
				else if (result != -EBUSY)
					unexpected_error.store(result);
			}
		});
	}
	while (ready.load(std::memory_order_acquire) < nr_threads)
		std::this_thread::yield();
	go.store(true, std::memory_order_release);
	for (auto &w : workers)
		w.join();

	REQUIRE(unexpected_error.load() == 0);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 1);
	const void *p = bpftime_map_lookup_elem_with_origin(map, &key, false);
	REQUIRE(p != nullptr);
	uint64_t value;
	std::memcpy(&value, p, sizeof(value));
	// Both encodings are nonzero. A writer with no successes cannot win.
	REQUIRE(value != 0);
	REQUIRE((value == last_written[0] || value == last_written[1]));
}

#if defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <sys/wait.h>

TEST_CASE("hash_table recovers stripe after child dies mid-upsert or mid-erase",
	  "[hash_table][dead_owner]")
{
	const std::string shm_name =
		"bpftime_hmap_recover_" + std::to_string(getpid());
	test_global_shm segment(shm_name.c_str());
	const long page_sz = sysconf(_SC_PAGESIZE);
	REQUIRE(page_sz >= 4096);
	const size_t val_sz = static_cast<size_t>(page_sz) * 2;
	const int map=bpftime_maps_create(7,"map",{.type=int(1),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(val_sz),.max_ents=uint32_t(4),.flags=0}); REQUIRE(map==7);
	

	auto make_half_guarded_buf = [&]() -> uint8_t * {
		void *p = mmap(nullptr, val_sz, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		REQUIRE(p != MAP_FAILED);
		REQUIRE(mprotect(static_cast<uint8_t *>(p) + page_sz, page_sz,
				 PROT_NONE) == 0);
		return static_cast<uint8_t *>(p);
	};

	// 1. Child dies with SIGSEGV inside elem_update() while holding the stripe lock,
	//    after counting and claiming a slot but before publishing it. The
	//    non-blocking path recovers the stripe; the claimed slot stays leaked.
	pid_t c1 = fork();
	REQUIRE(c1 >= 0);
	if (c1 == 0) {
		std::signal(SIGSEGV, SIG_DFL);
		uint8_t *bad_in = make_half_guarded_buf();
		uint32_t k = 7;
		(void)bpftime_map_update_elem_with_origin(map, &k, bad_in, 0, true);
		_exit(0);
	}
	int st1 = 0;
	REQUIRE(waitpid(c1, &st1, 0) == c1);
	REQUIRE(WIFSIGNALED(st1));

	std::vector<uint8_t> good_val(val_sz, 0x5a);
	uint32_t k7 = 7;
	REQUIRE(bpftime_map_lookup_elem_with_origin(map, &k7, false) == nullptr);
	REQUIRE(bpftime_map_update_elem_with_origin(map, &k7, good_val.data(), 0, false) == 0);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 2);

	// 2. Child dies with SIGSEGV inside elem_delete() while holding the stripe lock,
	//    while copying the value out, before unlinking. The element is intact;
	//    the blocking syscall path recovers the stripe and deletes it.
	pid_t c2 = fork();
	REQUIRE(c2 >= 0);
	if (c2 == 0) {
		std::signal(SIGSEGV, SIG_DFL);
		uint8_t *bad_out = make_half_guarded_buf();
		uint32_t k = 7;
		(void)bpftime_map_apply(map,3,&k,bad_out,0,true);
		_exit(0);
	}
	int st2 = 0;
	REQUIRE(waitpid(c2, &st2, 0) == c2);
	REQUIRE(WIFSIGNALED(st2));

	REQUIRE(bpftime_map_lookup_elem_with_origin(map, &k7, false) != nullptr);
	REQUIRE(bpftime_map_delete_elem_with_origin(map, &k7, false) == 0);
	REQUIRE(bpftime_map_lookup_elem_with_origin(map, &k7, false) == nullptr);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 1);

	// Both stripes keep working. The one slot leaked by the dead inserter
	// leaves this 4-slot map room for 3 elements.
	for (uint32_t k = 0; k < 3; ++k)
		REQUIRE(bpftime_map_update_elem_with_origin(map, &k, good_val.data(), 0, false) ==
			0);
	uint32_t k3 = 3;
	REQUIRE(bpftime_map_update_elem_with_origin(map, &k3, good_val.data(), 0, false) ==
		-E2BIG);
	REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(map)) == 4);
}
#endif

TEST_CASE("LRU eviction preserves busy errors under victim stripe contention",
          "[hash_table][concurrent][lru_hash]")
{
    test_global_shm segment("LRUVictimContention");
    constexpr size_t size = 64 << 10;
    const int map=bpftime_maps_create(7,"map",{.type=int(9),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(size),.max_ents=uint32_t(64),.flags=0}); REQUIRE(map==7);
    std::vector<uint8_t> value(size, 0x5a);
    uint32_t writer_key = 0, candidate = 0;
    // Put all initial victims on one stripe; insertions use another stripe.
    for (unsigned i = 0; i < 63; ++i) {
        while ((bpftime_rs_hash_hash(&candidate, sizeof(candidate)) & 63) != 0)
            ++candidate;
        if (i == 0) writer_key = candidate;
        REQUIRE(bpftime_map_update_elem_with_origin(map, &candidate, value.data(), BPF_ANY, true) == 0);
        ++candidate;
    }
    while ((bpftime_rs_hash_hash(&candidate, sizeof(candidate)) & 63) != 1)
        ++candidate;
    REQUIRE(bpftime_map_update_elem_with_origin(map, &candidate, value.data(), BPF_ANY, true) == 0);
    std::atomic<bool> stop{false}, started{false};
    std::thread writer([&] {
        while (!stop.load()) {
            (void)bpftime_map_update_elem_with_origin(map, &writer_key, value.data(), BPF_EXIST, true);
            started.store(true);
        }
    });
    while (!started.load()) std::this_thread::yield();
    bool valid = true;
    for (unsigned i = 0; i < 1000; ++i) {
        do { ++candidate; }
        while ((bpftime_rs_hash_hash(&candidate, sizeof(candidate)) & 63) != 1);
        const long rc = bpftime_map_update_elem_with_origin(map, &candidate, value.data(), BPF_ANY, false);
        valid &= rc == 0 || rc == -EBUSY;
    }
    stop.store(true);
    writer.join();
    REQUIRE(valid);
}
