#include "unit-test/common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <thread>
#include <linux/bpf.h>
#include <unistd.h>

using namespace bpftime;

TEST_CASE("Map-in-map syscall lookup rejects empty slots and zero inner fd",
	  "[maps][map_in_map]")
{
	test_managed_shm segment("bpftime_map_in_map_empty_", 128 * 1024);

	bpf_map_handler arr(0, BPF_MAP_TYPE_ARRAY_OF_MAPS, 4, 4, 2, 0, "arr", segment.shm);
	REQUIRE(arr.map_init(segment.shm) == 0);
	uint32_t key = 0, invalid_key = 2;
	int inner_fd = 17, replacement = 23;
	REQUIRE(arr.map_lookup_elem(&key, true) == nullptr);
	REQUIRE(arr.map_lookup_elem(&invalid_key, true) == nullptr);
	REQUIRE(arr.map_update_elem(&key, &inner_fd, 0, true) == 0);
	auto *stored = static_cast<const int *>(arr.map_lookup_elem(&key, true));
	REQUIRE((stored != nullptr && *stored == 17));
	// Array-of-maps updates accept only BPF_ANY.
	for (uint64_t flags : { 1ULL, 2ULL, 4ULL, 1ULL << 32 }) {
		errno = EDOM;
		CHECK(arr.map_update_elem(&key, &replacement, flags, true) ==
		      -EINVAL);
		CHECK(errno == EDOM);
	}

	bpf_map_handler hmap(1, BPF_MAP_TYPE_HASH_OF_MAPS, 4, 4, 4, 0, "hash",
			     segment.shm);
	REQUIRE(hmap.map_init(segment.shm) == 0);
	uint32_t hkey = 7;
	errno = EDOM;
	REQUIRE(hmap.map_lookup_elem(&hkey, true) == nullptr);
	REQUIRE(errno == EDOM);
	int zero_fd = 0;
	REQUIRE(hmap.map_update_elem(&hkey, &zero_fd, 0, true) == 0);
	REQUIRE(hmap.map_lookup_elem(&hkey, true) == nullptr);
	REQUIRE(errno == EDOM);
	REQUIRE(hmap.map_update_elem(&hkey, &inner_fd, 0, true) == 0);
	stored = static_cast<const int *>(hmap.map_lookup_elem(&hkey, true));
	REQUIRE((stored != nullptr && *stored == 17));
	arr.map_free(segment.shm);
	hmap.map_free(segment.shm);
}

TEST_CASE("Hash-of-maps lookups stay atomic and immune to slot reuse",
	  "[maps][map_in_map]")
{
	test_managed_shm segment("bpftime_hash_of_maps_conc_", 128 * 1024);
	bpf_map_handler map(1, BPF_MAP_TYPE_HASH_OF_MAPS, 4, 4, 4, 0, "hash",
			    segment.shm);
	REQUIRE(map.map_init(segment.shm) == 0);

	// 1. Concurrent updates never produce a torn inner id.
	const int ids[2] = { 0x01020304, 0x7f6e5d4c };
	uint32_t key = 1;
	REQUIRE(map.map_update_elem(&key, &ids[0], 0, true) == 0);
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> torn{ 0 }, failed{ 0 };
	std::thread torn_reader([&] {
		while (!stop.load(std::memory_order_relaxed)) {
			const int id =
				(int)(uintptr_t)map.map_lookup_elem(&key);
			if (id != ids[0] && id != ids[1])
				torn.fetch_add(1);
		}
	});
	for (int i = 0; i < 200000; ++i)
		if (map.map_update_elem(&key, &ids[i & 1], 0, true) != 0)
			failed.fetch_add(1);
	stop.store(true);
	torn_reader.join();
	REQUIRE(failed.load() == 0);
	REQUIRE(torn.load() == 0);

	// 2. Helper and syscall lookups never return another key's id on slot reuse.
	const uint32_t a = 1, b = 2;
	const int id_a = 0x0a0a0a0a, id_b = 0x0b0b0b0b;
	for (bool userspace : { false, true }) {
		REQUIRE(map.map_update_elem(&a, &id_a, 0, true) == 0);
		stop.store(false);
		std::atomic<uint64_t> hits{ 0 }, wrong{ 0 };
		std::thread reader([&] {
			while (!stop.load(std::memory_order_relaxed)) {
				int id = 0;
				if (userspace) {
					auto *p = static_cast<const int *>(
						map.map_lookup_elem(&a, true));
					if (!p)
						continue;
					id = *p;
				} else {
					id = (int)(uintptr_t)
						     map.map_lookup_elem(&a);
					if (id == 0)
						continue;
				}
				if (id == id_a)
					hits.fetch_add(1, std::memory_order_relaxed);
				else
					wrong.fetch_add(1, std::memory_order_relaxed);
			}
		});
		for (int i = 0; i < 200000; ++i) {
			(void)map.map_delete_elem(&a, true);
			(void)map.map_update_elem(&b, &id_b, 0, true);
			(void)map.map_delete_elem(&b, true);
			(void)map.map_update_elem(&a, &id_a, 0, true);
		}
		stop.store(true);
		reader.join();
		REQUIRE(hits.load() > 0);
		REQUIRE(wrong.load() == 0);
	}
	map.map_free(segment.shm);
}
