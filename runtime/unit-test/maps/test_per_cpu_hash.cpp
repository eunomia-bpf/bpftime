#include "../common_def.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/userspace/array_map.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <handler/map_handler.hpp>
#include "linux/bpf.h"
#include <sched.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace boost::interprocess;
using namespace bpftime;

TEST_CASE("Per-CPU maps keep each CPU's value 8-byte aligned, as the bpf syscall does",
	  "[maps][per_cpu]")
{
	const test_shm_name shm_name("_PER_CPU_STRIDE_SHM");
	shm_remove remover(shm_name);
	managed_shared_memory mem(create_only, shm_name, 1 << 20);
	// Three CPUs of a 4-byte value, each padded to 8 bytes.
	const uint32_t in[6] = { 10, 0, 11, 0, 12, 0 };
	uint32_t zero = 0;
	array_map_impl array(mem, 4, 1, 3);
	REQUIRE(array.elem_update_userspace(&zero, in, 0) == 0);
	auto *a = static_cast<const uint32_t *>(array.elem_lookup_userspace(&zero));
	REQUIRE((a != nullptr && a[0] == 10 && a[2] == 11 && a[4] == 12));
	hash_map_impl hash(mem, per_cpu_hash_tag{}, 4, 4, 1, 3);
	REQUIRE(hash.elem_update_userspace(&zero, in, 0) == 0);
	auto *h = static_cast<const uint32_t *>(hash.elem_lookup_userspace(&zero));
	REQUIRE((h != nullptr && h[0] == 10 && h[2] == 11 && h[4] == 12));
}

TEST_CASE("LRU per-CPU maps preserve CPU slices and avoid SHM leaks under eviction",
	  "[maps][lru_percpu]")
{
	shm_remove remover("BPFTIME_LRU_PERCPU_TEST_" + std::to_string(getpid()));
	managed_shared_memory mem(create_only, remover.filename.c_str(), 2 << 20);
	bpf_map_handler map(0, BPF_MAP_TYPE_LRU_PERCPU_HASH, 4, 3, 2, 0,
			    "sched_times", mem);
	REQUIRE(map.map_init(mem) == 0);
	const size_t ncpu = map.get_userspace_value_size() / 8;
	REQUIRE(ncpu > 0);
	std::vector<uint64_t> values(ncpu, 0x010203), out(ncpu);
	uint32_t hot = 1, cold = 2, fresh = 3;
	REQUIRE(map.map_update_elem(&hot, values.data(), BPF_NOEXIST, true) == 0);
	REQUIRE(map.map_update_elem(&cold, values.data(), BPF_ANY, true) == 0);
	const uint8_t replacement[3] = { 4, 5, 6 }, zero[3] = {};
	ensure_on_certain_cpu<void>(sched_getcpu(), [&] {
		int cpu = my_sched_getcpu();
		REQUIRE(cpu >= 0);
		REQUIRE(size_t(cpu) < ncpu);
		REQUIRE(map.map_update_elem(&hot, replacement, BPF_EXIST) == 0);
		// Syscall reads preserve helper-side recency order.
		REQUIRE(map.map_lookup_elem(&cold, true) != nullptr);
		REQUIRE(map.map_update_elem(&fresh, replacement, BPF_NOEXIST) == 0);
		REQUIRE(map.map_lookup_elem(&cold, true) == nullptr);
		auto *slots = static_cast<const uint8_t *>(
			map.map_lookup_elem(&fresh, true));
		REQUIRE(slots != nullptr);
		for (size_t i = 0; i < ncpu; ++i)
			REQUIRE(std::memcmp(slots + i * 8,
					    i == size_t(cpu) ? replacement : zero,
					    3) == 0);
	});
	REQUIRE(map.map_lookup_and_delete_elem(&hot, out.data(), true) == 0);
	const size_t free_memory = mem.get_free_memory();
	for (uint32_t key = 4; key < 2000; ++key)
		REQUIRE(map.map_update_elem(&key, values.data(), BPF_ANY, true) == 0);
	REQUIRE(mem.get_free_memory() == free_memory);
	map.map_free(mem);
}

TEST_CASE("per-CPU hash lookup_and_delete clamps copy to ncpu when slots > ncpu",
	  "[maps][per_cpu_hash]")
{
	shm_remove remover("BPFTIME_PERCPU_SLOTS_" + std::to_string(getpid()));
	managed_shared_memory mem(create_only, remover.filename.c_str(), 1 << 20);
	hash_map_impl map(mem, per_cpu_hash_tag{}, sizeof(uint32_t),
			  sizeof(uint64_t), 16, 4, 8);
	uint32_t key = 7;
	uint64_t in[4] = { 11, 22, 33, 44 }, out[5] = { 0, 0, 0, 0, 0xdeadbeefcafeULL };
	REQUIRE(map.elem_update_userspace(&key, in, BPF_ANY) == 0);
	REQUIRE(map.lookup_and_delete_userspace(&key, out) == 0);
	REQUIRE(std::memcmp(out, in, sizeof(in)) == 0);
	REQUIRE(out[4] == 0xdeadbeefcafeULL);
	REQUIRE(map.elem_lookup_userspace(&key) == nullptr);
}
