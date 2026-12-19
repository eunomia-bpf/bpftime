#include "unit-test/common_def.hpp"
#include <bpf_map/userspace/array_map.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <string>
#include <thread>
#include <unistd.h>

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

TEST_CASE("Map-in-map syscall lookup rejects empty slots and zero inner fd",
	  "[maps][map_in_map]")
{
	const std::string shm_name =
		"bpftime_map_in_map_empty_" + std::to_string(getpid());
	shm_cleanup cleanup(shm_name.c_str());
	managed_shared_memory segment(create_only, shm_name.c_str(), 128 * 1024);

	array_map_impl arr(array_map_kind::MAP_OF_MAPS, segment, 2);
	uint32_t key = 0, invalid_key = 2;
	int inner_fd = 17, replacement = 23;
	REQUIRE(arr.elem_lookup_userspace(&key) == nullptr);
	REQUIRE(arr.elem_lookup_userspace(&invalid_key) == nullptr);
	REQUIRE(arr.elem_update(&key, &inner_fd, 0) == 0);
	auto *stored = static_cast<int *>(arr.elem_lookup_userspace(&key));
	REQUIRE((stored != nullptr && *stored == 17));
	// Array-of-maps updates accept only BPF_ANY.
	for (uint64_t flags : { 1ULL, 2ULL, 4ULL, 1ULL << 32 }) {
		errno = EDOM;
		CHECK(arr.elem_update(&key, &replacement, flags) == -EINVAL);
		CHECK(errno == EDOM);
	}

	hash_map_of_maps_impl hmap(segment, sizeof(uint32_t), 4, 0);
	uint32_t hkey = 7;
	errno = EDOM;
	REQUIRE(hmap.elem_lookup_userspace(&hkey) == nullptr);
	REQUIRE(errno == EDOM);
	int zero_fd = 0;
	REQUIRE(hmap.elem_update(&hkey, &zero_fd, 0) == 0);
	REQUIRE(hmap.elem_lookup_userspace(&hkey) == nullptr);
	REQUIRE(errno == EDOM);
	REQUIRE(hmap.elem_update(&hkey, &inner_fd, 0) == 0);
	stored = static_cast<int *>(hmap.elem_lookup_userspace(&hkey));
	REQUIRE((stored != nullptr && *stored == 17));
}

TEST_CASE("Hash-of-maps lookups stay atomic and immune to slot reuse",
	  "[maps][map_in_map]")
{
	const std::string shm_name =
		"bpftime_hash_of_maps_conc_" + std::to_string(getpid());
	shm_cleanup cleanup(shm_name.c_str());
	managed_shared_memory segment(create_only, shm_name.c_str(), 128 * 1024);
	hash_map_of_maps_impl map(segment, sizeof(uint32_t), 4, 0);

	// 1. Concurrent updates never produce a torn inner id.
	const int ids[2] = { 0x01020304, 0x7f6e5d4c };
	uint32_t key = 1;
	REQUIRE(map.elem_update(&key, &ids[0], 0) == 0);
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> torn{ 0 }, failed{ 0 };
	std::thread torn_reader([&] {
		while (!stop.load(std::memory_order_relaxed)) {
			const int id = (int)(uintptr_t)map.elem_lookup(&key);
			if (id != ids[0] && id != ids[1])
				torn.fetch_add(1);
		}
	});
	for (int i = 0; i < 200000; ++i)
		if (map.elem_update(&key, &ids[i & 1], 0) != 0)
			failed.fetch_add(1);
	stop.store(true);
	torn_reader.join();
	REQUIRE(failed.load() == 0);
	REQUIRE(torn.load() == 0);

	// 2. Helper and syscall lookups never return another key's id on slot reuse.
	const uint32_t a = 1, b = 2;
	const int id_a = 0x0a0a0a0a, id_b = 0x0b0b0b0b;
	for (bool userspace : { false, true }) {
		REQUIRE(map.elem_update(&a, &id_a, 0) == 0);
		stop.store(false);
		std::atomic<uint64_t> hits{ 0 }, wrong{ 0 };
		std::thread reader([&] {
			while (!stop.load(std::memory_order_relaxed)) {
				int id = 0;
				if (userspace) {
					auto *p = static_cast<int *>(
						map.elem_lookup_userspace(&a));
					if (!p)
						continue;
					id = *p;
				} else {
					id = (int)(uintptr_t)map.elem_lookup(&a);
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
			(void)map.elem_delete(&a);
			(void)map.elem_update(&b, &id_b, 0);
			(void)map.elem_delete(&b);
			(void)map.elem_update(&a, &id_a, 0);
		}
		stop.store(true);
		reader.join();
		REQUIRE(hits.load() > 0);
		REQUIRE(wrong.load() == 0);
	}
}
