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
	test_global_shm segment("bpftime_map_in_map_empty_");

	const int arr=bpftime_maps_create(7,"arr",{.type=int(BPF_MAP_TYPE_ARRAY_OF_MAPS),.key_size=uint32_t(4),.value_size=uint32_t(4),.max_ents=uint32_t(2),.flags=0}); REQUIRE(arr==7);
	
	uint32_t key = 0, invalid_key = 2;
	int inner_fd = 17, replacement = 23;
	REQUIRE(bpftime_map_lookup_elem_with_origin(arr, &key, true) == nullptr);
	REQUIRE(bpftime_map_lookup_elem_with_origin(arr, &invalid_key, true) == nullptr);
	REQUIRE(bpftime_map_update_elem_with_origin(arr, &key, &inner_fd, 0, true) == 0);
	auto *stored = static_cast<const int *>(bpftime_map_lookup_elem_with_origin(arr, &key, true));
	REQUIRE((stored != nullptr && *stored == 17));
	// Array-of-maps updates accept only BPF_ANY.
	for (uint64_t flags : { 1ULL, 2ULL, 4ULL, 1ULL << 32 }) {
		errno = EDOM;
		CHECK(bpftime_map_update_elem_with_origin(arr, &key, &replacement, flags, true) ==
		      -EINVAL);
		CHECK(errno == EDOM);
	}

	const int hmap=bpftime_maps_create(8,"hmap",{.type=int(13),.key_size=uint32_t(4),.value_size=uint32_t(4),.max_ents=uint32_t(4),.flags=0}); REQUIRE(hmap==8);
	
	uint32_t hkey = 7;
	errno = EDOM;
	REQUIRE(bpftime_map_lookup_elem_with_origin(hmap, &hkey, true) == nullptr);
	REQUIRE(errno == EDOM);
	int zero_fd = 0;
	REQUIRE(bpftime_map_update_elem_with_origin(hmap, &hkey, &zero_fd, 0, true) == 0);
	REQUIRE(bpftime_map_lookup_elem_with_origin(hmap, &hkey, true) == nullptr);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_map_update_elem_with_origin(hmap, &hkey, &inner_fd, 0, true) == 0);
	stored = static_cast<const int *>(bpftime_map_lookup_elem_with_origin(hmap, &hkey, true));
	REQUIRE((stored != nullptr && *stored == 17));
	bpftime_close(arr);
	bpftime_close(hmap);
}

TEST_CASE("Hash-of-maps lookups stay atomic and immune to slot reuse",
	  "[maps][map_in_map]")
{
	test_global_shm segment("bpftime_hash_of_maps_conc_");
	const int map=bpftime_maps_create(8,"map",{.type=int(13),.key_size=uint32_t(4),.value_size=uint32_t(4),.max_ents=uint32_t(4),.flags=0}); REQUIRE(map==8);
	

	// 1. Concurrent updates never produce a torn inner id.
	const int ids[2] = { 0x01020304, 0x7f6e5d4c };
	uint32_t key = 1;
	REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &ids[0], 0, true) == 0);
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> torn{ 0 }, failed{ 0 };
	std::thread torn_reader([&] {
		while (!stop.load(std::memory_order_relaxed)) {
			const int id =
				(int)(uintptr_t)bpftime_map_lookup_elem_with_origin(map, &key, false);
			if (id != ids[0] && id != ids[1])
				torn.fetch_add(1);
		}
	});
	for (int i = 0; i < 200000; ++i)
		if (bpftime_map_update_elem_with_origin(map, &key, &ids[i & 1], 0, true) != 0)
			failed.fetch_add(1);
	stop.store(true);
	torn_reader.join();
	REQUIRE(failed.load() == 0);
	REQUIRE(torn.load() == 0);

	// 2. Helper and syscall lookups never return another key's id on slot reuse.
	const uint32_t a = 1, b = 2;
	const int id_a = 0x0a0a0a0a, id_b = 0x0b0b0b0b;
	for (bool userspace : { false, true }) {
		REQUIRE(bpftime_map_update_elem_with_origin(map, &a, &id_a, 0, true) == 0);
		stop.store(false);
		std::atomic<uint64_t> hits{ 0 }, wrong{ 0 };
		std::thread reader([&] {
			while (!stop.load(std::memory_order_relaxed)) {
				int id = 0;
				if (userspace) {
					auto *p = static_cast<const int *>(
						bpftime_map_lookup_elem_with_origin(map, &a, true));
					if (!p)
						continue;
					id = *p;
				} else {
					id = (int)(uintptr_t)
						     bpftime_map_lookup_elem_with_origin(map, &a, false);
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
			(void)bpftime_map_delete_elem_with_origin(map, &a, true);
			(void)bpftime_map_update_elem_with_origin(map, &b, &id_b, 0, true);
			(void)bpftime_map_delete_elem_with_origin(map, &b, true);
			(void)bpftime_map_update_elem_with_origin(map, &a, &id_a, 0, true);
		}
		stop.store(true);
		reader.join();
		REQUIRE(hits.load() > 0);
		REQUIRE(wrong.load() == 0);
	}
	bpftime_close(map);
}
