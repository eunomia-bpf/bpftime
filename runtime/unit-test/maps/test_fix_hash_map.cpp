#include "unit-test/common_def.hpp"
#include <bpf_map/userspace/hash_table.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cerrno>
#include <linux/bpf.h>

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

TEST_CASE("Fixed hash iteration scans adjusted bucket count",
	  "[maps][hash][iteration]")
{
	static const test_shm_name shm_name("bpftime_fix_hash_iteration_test");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory segment(create_only, shm_name, 65536);

	constexpr size_t requested_buckets = 10;
	const size_t actual_buckets =
		bpftime_hasher::next_prime(requested_buckets);
	REQUIRE(actual_buckets > requested_buckets);

	hash_map_impl map(segment, requested_buckets, sizeof(uint32_t),
			  sizeof(uint64_t));

	uint32_t key = 0;
	for (;; ++key) {
		if (bpftime_hasher::hash_func(&key, sizeof(key)) % actual_buckets ==
		    actual_buckets - 1)
			break;
	}
	uint64_t value = 0x123456789abcdef0ULL;
	REQUIRE(map.elem_update(&key, &value, 0) == 0);

	uint32_t next_key = 0;
	REQUIRE(map.map_get_next_key(nullptr, &next_key) == 0);
	REQUIRE(next_key == key);
}

TEST_CASE("Fixed hash map rejects invalid high-bit flags and full BPF_ANY inserts",
	  "[maps][hash]")
{
	static const test_shm_name shm_name("bpftime_fix_hash_errors_test");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory segment(create_only, shm_name, 65536);

	hash_map_impl map(segment, 1, sizeof(uint32_t), sizeof(uint64_t));
	uint32_t key = 1, other_key = 2;
	uint64_t v1 = 11, v2 = 22;

	REQUIRE(map.elem_update(&key, &v1, BPF_ANY) == 0);

	// BPF_ANY inserting a new key when full reports -E2BIG without touching errno.
	errno = EDOM;
	REQUIRE(map.elem_update(&other_key, &v1, BPF_ANY) == -E2BIG);
	REQUIRE(map.elem_lookup(&other_key) == nullptr);

	// Unknown flags, including bits above the low 32 (where truncation to
	// uint32_t would alias BPF_ANY), are rejected without mutating values.
	for (uint64_t bad_flags : { uint64_t{ 3 }, uint64_t{ 1 } << 32 }) {
		REQUIRE(map.elem_update(&key, &v2, bad_flags) == -EINVAL);
		REQUIRE(*static_cast<uint64_t *>(map.elem_lookup(&key)) == v1);
	}
	REQUIRE(errno == EDOM);
}

TEST_CASE("Fixed hash retains large keys through full capacity and churn",
	  "[maps][hash]")
{
	static const test_shm_name shm_name("bpftime_fix_hash_large_keys");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory segment(create_only, shm_name, 1 << 20);
	struct large_key {
		uint64_t words[512]{};
	};
	constexpr int capacity = 16;
	hash_map_impl map(segment, capacity, sizeof(large_key), sizeof(int));
	large_key key;
	for (int round = 0; round < 8; ++round) {
		for (int i = 0; i < capacity; ++i) {
			key.words[511] = round * capacity + i;
			REQUIRE(map.elem_update(&key, &i, BPF_NOEXIST) == 0);
		}
		++key.words[511];
		REQUIRE(map.elem_update(&key, &round, BPF_NOEXIST) == -E2BIG);
		for (int i = 0; i < capacity; ++i) {
			key.words[511] = round * capacity + i;
			const auto *value = static_cast<const int *>(map.elem_lookup(&key));
			REQUIRE(value != nullptr);
			REQUIRE(*value == i);
			REQUIRE(map.elem_delete(&key) == 0);
		}
		REQUIRE(map.map_get_next_key(nullptr, &key) == -ENOENT);
	}
}
