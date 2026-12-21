#include "unit-test/common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cerrno>
#include <linux/bpf.h>

using namespace bpftime;

TEST_CASE("Fixed hash iteration scans adjusted bucket count",
	  "[maps][hash][iteration]")
{
	test_global_shm segment("bpftime_fix_hash_iteration_test");

	constexpr size_t requested_buckets = 10;
	const size_t actual_buckets =
		bpftime_rs_hash_next_pow2(requested_buckets);
	REQUIRE(actual_buckets > requested_buckets);

	const int map=bpftime_maps_create(7,"map",{.type=int(1),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(requested_buckets),.flags=0}); REQUIRE(map==7);

	uint32_t key = 0;
	for (;; ++key) {
		if (bpftime_rs_hash_hash(&key, sizeof(key)) % actual_buckets ==
		    actual_buckets - 1)
			break;
	}
	uint64_t value = 0x123456789abcdef0ULL;
	REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &value, 0, false) == 0);

	uint32_t next_key = 0;
	REQUIRE(bpftime_map_get_next_key(map,nullptr,&next_key) == 0);
	REQUIRE(next_key == key);
}

TEST_CASE("Fixed hash map rejects invalid high-bit flags and full BPF_ANY inserts",
	  "[maps][hash]")
{
	test_global_shm segment("bpftime_fix_hash_errors_test");

	const int map=bpftime_maps_create(7,"map",{.type=int(1),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(1),.flags=0}); REQUIRE(map==7);
	uint32_t key = 1, other_key = 2;
	uint64_t v1 = 11, v2 = 22;

	REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &v1, BPF_ANY, false) == 0);

	// BPF_ANY inserting a new key when full reports -E2BIG without touching errno.
	errno = EDOM;
	REQUIRE(bpftime_map_update_elem_with_origin(map, &other_key, &v1, BPF_ANY, false) == -E2BIG);
	REQUIRE(bpftime_map_lookup_elem_with_origin(map, &other_key, false) == nullptr);

	// Unknown flags, including bits above the low 32 (where truncation to
	// uint32_t would alias BPF_ANY), are rejected without mutating values.
	for (uint64_t bad_flags : { uint64_t{ 3 }, uint64_t{ 1 } << 32 }) {
		REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &v2, bad_flags, false) == -EINVAL);
		REQUIRE(*static_cast<const uint64_t *>(bpftime_map_lookup_elem_with_origin(map, &key, false)) == v1);
	}
	REQUIRE(errno == EDOM);
}

TEST_CASE("Fixed hash retains large keys through full capacity and churn",
	  "[maps][hash]")
{
	test_global_shm segment("bpftime_fix_hash_large_keys");
	struct large_key {
		uint64_t words[512]{};
	};
	constexpr int capacity = 16;
	const int map=bpftime_maps_create(7,"map",{.type=int(1),.key_size=uint32_t(sizeof(large_key)),.value_size=uint32_t(sizeof(int)),.max_ents=uint32_t(capacity),.flags=0}); REQUIRE(map==7);
	large_key key;
	for (int round = 0; round < 8; ++round) {
		for (int i = 0; i < capacity; ++i) {
			key.words[511] = round * capacity + i;
			REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &i, BPF_NOEXIST, false) == 0);
		}
		++key.words[511];
		REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &round, BPF_NOEXIST, false) == -E2BIG);
		for (int i = 0; i < capacity; ++i) {
			key.words[511] = round * capacity + i;
			const auto *value = static_cast<const int *>(bpftime_map_lookup_elem_with_origin(map, &key, false));
			REQUIRE(value != nullptr);
			REQUIRE(*value == i);
			REQUIRE(bpftime_map_delete_elem_with_origin(map, &key, false) == 0);
		}
		REQUIRE(bpftime_map_get_next_key(map,nullptr,&key) == -ENOENT);
	}
}
