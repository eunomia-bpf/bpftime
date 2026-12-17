/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime project
 * All rights reserved.
 */

#include "catch2/catch_test_macros.hpp"
#include "catch2/catch_message.hpp"

#include <bpf_map/userspace/fix_hash_map.hpp>
#include "../common_def.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <array>
#include <cstring>
#include <cerrno>
#include <cstdlib>
#include <set>
#include "linux/bpf.h"

using namespace boost::interprocess;
using namespace bpftime;

namespace
{
struct shm_cleanup {
	explicit shm_cleanup(const char *name) : name(name)
	{
		shared_memory_object::remove(name);
	}
	~shm_cleanup()
	{
		shared_memory_object::remove(name);
	}
	const char *name;
};
} // namespace

// Basic LRU Hash Map functionality tests against the preallocated
// fixed-slot backend, backed by a real managed shared memory segment.
TEST_CASE("LRU Hash Map Basic Operations", "[lru_hash][basic]")
{
	const test_shm_name shm_name("LRUHashMapBasicTestShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 1024 * 1024);

	const size_t map_capacity = 10;
	lru_hash_map_impl lru_map(shm, map_capacity, sizeof(uint32_t),
				  sizeof(uint64_t));

	SECTION("Insert and Lookup Operations")
	{
		// Insert some elements
		for (uint32_t i = 0; i < map_capacity; i++) {
			uint64_t value = i * 100;
			REQUIRE(lru_map.elem_update(&i, &value, BPF_NOEXIST) ==
				0);
		}

		// Verify all elements can be found
		for (uint32_t i = 0; i < map_capacity; i++) {
			void *result = lru_map.elem_lookup(&i);
			REQUIRE(result != nullptr);
			REQUIRE(*(uint64_t *)result == i * 100);
		}
	}

	SECTION("LRU Eviction Test")
	{
		// Fill up to capacity
		for (uint32_t i = 0; i < map_capacity; i++) {
			uint64_t value = i;
			REQUIRE(lru_map.elem_update(&i, &value, BPF_NOEXIST) ==
				0);
		}

		// Read oldest key=0 plus keys 2..N-1 so key=1 becomes the true LRU
		// (distinguishes LRU recency refresh from FIFO eviction).
		uint32_t oldest_key = 0;
		REQUIRE(lru_map.elem_lookup(&oldest_key) != nullptr);
		for (uint32_t i = 2; i < map_capacity; i++) {
			void *result = lru_map.elem_lookup(&i);
			REQUIRE(result != nullptr);
		}

		// Insert a new element; key=1 should be evicted while key=0 survives
		uint32_t new_key = map_capacity;
		uint64_t new_value = 999;
		REQUIRE(lru_map.elem_update(&new_key, &new_value,
					     BPF_NOEXIST) == 0);

		// Verify the new element and refreshed oldest key=0 both exist
		void *result = lru_map.elem_lookup(&new_key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == new_value);
		result = lru_map.elem_lookup(&oldest_key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == 0);

		// Verify untouched key=1 was evicted and lookup sets ENOENT
		uint32_t evicted_key = 1;
		errno = 0;
		result = lru_map.elem_lookup(&evicted_key);
		REQUIRE(result == nullptr);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Update and Delete Operations")
	{
		uint32_t key = 42;
		uint64_t value1 = 123;
		uint64_t value2 = 456;

		// Insert element
		REQUIRE(lru_map.elem_update(&key, &value1, BPF_NOEXIST) == 0);

		// Update element
		REQUIRE(lru_map.elem_update(&key, &value2, BPF_EXIST) == 0);

		void *result = lru_map.elem_lookup(&key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == value2);

		// Delete element
		REQUIRE(lru_map.elem_delete(&key) == 0);

		errno = 0;
		result = lru_map.elem_lookup(&key);
		REQUIRE(result == nullptr);
		REQUIRE(errno == ENOENT);

		// Deleting again should fail
		errno = 0;
		REQUIRE(lru_map.elem_delete(&key) == -1);
		REQUIRE(errno == ENOENT);
	}
}

// Update flags test (BPF_EXIST, BPF_NOEXIST, BPF_ANY)
TEST_CASE("LRU Hash Map Update Flags", "[lru_hash][flags]")
{
	const test_shm_name shm_name("LRUHashMapFlagsTestShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 1024 * 1024);

	lru_hash_map_impl lru_map(shm, 10, sizeof(uint32_t),
				  sizeof(uint64_t));

	uint32_t key = 123;
	uint64_t value1 = 456;
	uint64_t value2 = 789;

	SECTION("BPF_NOEXIST flag tests")
	{
		// In an empty map, inserting with BPF_NOEXIST should succeed
		REQUIRE(lru_map.elem_update(&key, &value1, BPF_NOEXIST) == 0);

		void *result = lru_map.elem_lookup(&key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == value1);

		// Re-inserting the same key should fail
		errno = 0;
		REQUIRE(lru_map.elem_update(&key, &value2, BPF_NOEXIST) == -1);
		REQUIRE(errno == EEXIST);
	}

	SECTION("BPF_EXIST flag tests")
	{
		// Insert an element first
		REQUIRE(lru_map.elem_update(&key, &value1, BPF_NOEXIST) == 0);

		// Updating with BPF_EXIST should succeed
		REQUIRE(lru_map.elem_update(&key, &value2, BPF_EXIST) == 0);

		void *result = lru_map.elem_lookup(&key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == value2);

		// Delete element
		REQUIRE(lru_map.elem_delete(&key) == 0);

		// Using BPF_EXIST on a non-existent key should fail
		errno = 0;
		REQUIRE(lru_map.elem_update(&key, &value1, BPF_EXIST) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("BPF_ANY flag tests")
	{
		// BPF_ANY should succeed for a non-existent key
		REQUIRE(lru_map.elem_update(&key, &value1, BPF_ANY) == 0);

		// BPF_ANY should also succeed for an existing key
		REQUIRE(lru_map.elem_update(&key, &value2, BPF_ANY) == 0);

		void *result = lru_map.elem_lookup(&key);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == value2);
	}
}

// Capacity and iteration tests
TEST_CASE("LRU Hash Map Capacity Limits", "[lru_hash][capacity]")
{
	const test_shm_name shm_name("LRUHashMapCapacityTestShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 1024 * 1024);

	const size_t small_capacity = 5;
	lru_hash_map_impl lru_map(shm, small_capacity, sizeof(uint32_t),
				  sizeof(uint64_t));

	// Fill up to capacity
	for (uint32_t i = 0; i < small_capacity; i++) {
		uint64_t value = i * 10;
		REQUIRE(lru_map.elem_update(&i, &value, BPF_NOEXIST) == 0);
	}

	// Verify all elements exist
	for (uint32_t i = 0; i < small_capacity; i++) {
		void *result = lru_map.elem_lookup(&i);
		REQUIRE(result != nullptr);
		REQUIRE(*(uint64_t *)result == i * 10);
	}

	// Inserting an extra element should trigger LRU eviction instead of
	// failing, and the map must never exceed its capacity.
	uint32_t extra_key = small_capacity;
	uint64_t extra_value = 999;
	REQUIRE(lru_map.elem_update(&extra_key, &extra_value, BPF_NOEXIST) ==
		0);

	// Verify the new element exists
	void *result = lru_map.elem_lookup(&extra_key);
	REQUIRE(result != nullptr);
	REQUIRE(*(uint64_t *)result == extra_value);

	// Exactly one old key was evicted, so the element count is unchanged.
	uint32_t cur = 0;
	size_t visited = 0;
	REQUIRE(lru_map.map_get_next_key(nullptr, &cur) == 0);
	for (;;) {
		++visited;
		uint32_t next = 0;
		if (lru_map.map_get_next_key(&cur, &next) != 0)
			break;
		cur = next;
	}
	REQUIRE(visited == small_capacity);

	SECTION("Large keys (>64 bytes) evict cleanly without heap allocation")
	{
		constexpr size_t large_key_size = 96;
		lru_hash_map_impl big_map(shm, 4, large_key_size,
					  sizeof(uint64_t));
		auto make_key = [](uint64_t id) {
			std::array<uint8_t, large_key_size> k{};
			std::memcpy(k.data(), &id, sizeof(id));
			k[large_key_size - 1] = static_cast<uint8_t>(id ^ 0x5a);
			return k;
		};
		for (uint64_t i = 0; i < 6; ++i) {
			auto k = make_key(i);
			uint64_t v = i * 100 + 7;
			REQUIRE(big_map.elem_update(k.data(), &v,
						    BPF_NOEXIST) == 0);
		}
		auto k0 = make_key(0);
		auto k5 = make_key(5);
		REQUIRE(big_map.elem_lookup(k0.data()) == nullptr);
		void *found = big_map.elem_lookup(k5.data());
		REQUIRE(found != nullptr);
		REQUIRE(*static_cast<uint64_t *>(found) == 507);
	}
}

TEST_CASE("LRU Hash Map Iteration", "[lru_hash][iterator]")
{
	const test_shm_name shm_name("LRUHashMapIterTestShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 1024 * 1024);

	const size_t map_capacity = 8;
	lru_hash_map_impl lru_map(shm, map_capacity, sizeof(uint32_t),
				  sizeof(uint64_t));

	SECTION("Iterate all keys with map_get_next_key")
	{
		// empty map: first next should fail
		uint32_t next_key = 0;
		errno = 0;
		REQUIRE(lru_map.map_get_next_key(nullptr, &next_key) == -1);
		REQUIRE(errno == ENOENT);

		// fill some keys
		uint32_t keys[] = { 10, 20, 30, 40 };
		for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
			uint64_t value = keys[i] * 2;
			REQUIRE(lru_map.elem_update(&keys[i], &value,
						     BPF_NOEXIST) == 0);
		}

		// start iteration from nullptr
		uint32_t cur = 0;
		std::set<uint32_t> visited;
		int ret = lru_map.map_get_next_key(nullptr, &cur);
		while (ret == 0) {
			visited.insert(cur);
			ret = lru_map.map_get_next_key(&cur, &cur);
		}
		REQUIRE(errno == ENOENT);

		// verify all inserted keys visited (order unspecified)
		for (auto k : keys)
			REQUIRE(visited.count(k) == 1);

		// calling with a non-existent key should return first key
		uint32_t bogus = 9999;
		REQUIRE(lru_map.map_get_next_key(&bogus, &next_key) == 0);
		REQUIRE(visited.count(next_key) == 1);
	}
}
