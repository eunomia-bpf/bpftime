#include "../common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include "linux/bpf.h"
#include <platform_utils.hpp>
#include <unistd.h>
#include <vector>

using namespace bpftime;

TEST_CASE("LRU per-CPU maps preserve CPU slices and avoid SHM leaks under eviction",
	  "[maps][lru_percpu]")
{
	test_global_shm mem("BPFTIME_LRU_PERCPU_TEST_");
	const int map=bpftime_maps_create(7,"map",{.type=int(BPF_MAP_TYPE_LRU_PERCPU_HASH),.key_size=uint32_t(4),.value_size=uint32_t(3),.max_ents=uint32_t(2),.flags=0}); REQUIRE(map==7);
	
	const size_t ncpu = bpftime_map_value_size_from_syscall(map) / 8;
	REQUIRE(ncpu > 0);
	std::vector<uint64_t> values(ncpu, 0x010203), out(ncpu);
	uint32_t hot = 1, cold = 2, fresh = 3;
	REQUIRE(bpftime_map_update_elem_with_origin(map, &hot, values.data(), BPF_NOEXIST, true) == 0);
	REQUIRE(bpftime_map_update_elem_with_origin(map, &cold, values.data(), BPF_ANY, true) == 0);
	const uint8_t replacement[3] = { 4, 5, 6 }, zero[3] = {};
	{
		scoped_async_vcpu_override lease(int(ncpu - 1));
		int cpu = my_sched_getcpu();
		REQUIRE(cpu >= 0);
		REQUIRE(size_t(cpu) < ncpu);
		REQUIRE(bpftime_map_update_elem_with_origin(map, &hot, replacement, BPF_EXIST, false) == 0);
		// Syscall reads preserve helper-side recency order.
		REQUIRE(bpftime_map_lookup_elem_with_origin(map, &cold, true) != nullptr);
		REQUIRE(bpftime_map_update_elem_with_origin(map, &fresh, replacement, BPF_NOEXIST, false) == 0);
		REQUIRE(bpftime_map_lookup_elem_with_origin(map, &cold, true) == nullptr);
		auto *slots = static_cast<const uint8_t *>(
			bpftime_map_lookup_elem_with_origin(map, &fresh, true));
		REQUIRE(slots != nullptr);
		for (size_t i = 0; i < ncpu; ++i)
			REQUIRE(std::memcmp(slots + i * 8,
					    i == size_t(cpu) ? replacement : zero,
					    3) == 0);
	}
	REQUIRE(bpftime_map_apply(map,3,&hot,out.data(),0,true) == 0);
	const auto *storage = bpftime_map_storage(map);
	for (uint32_t key = 4; key < 2000; ++key)
		REQUIRE(bpftime_map_update_elem_with_origin(map, &key, values.data(), BPF_ANY, true) == 0);
	REQUIRE(bpftime_map_storage(map) == storage);
	bpftime_close(map);
}

TEST_CASE("per-CPU hash lookup_and_delete clamps copy to ncpu when slots > ncpu",
	  "[maps][per_cpu_hash]")
{
	test_global_shm mem("BPFTIME_PERCPU_SLOTS_");
	const int map=bpftime_maps_create(7,"map",{.type=int(5),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(16),.flags=0}); REQUIRE(map==7);
	uint32_t key = 7;
	std::vector<uint64_t> in(online_cpu_count()),out(in.size()+1,0xdeadbeefcafeULL);
    for(size_t i=0;i<in.size();++i)in[i]=11*(i+1);
    REQUIRE(bpftime_map_update_elem_with_origin(map, &key, in.data(), BPF_ANY, true) == 0);
	REQUIRE(bpftime_map_apply(map,3,&key,out.data(),0,true) == 0);
	REQUIRE(std::memcmp(out.data(),in.data(),in.size()*8) == 0);
	REQUIRE(out.back() == 0xdeadbeefcafeULL);
	REQUIRE(bpftime_rs_hash_lookup_ptr(bpftime_map_storage(map), &key, nullptr, 0) ==
		nullptr);
}
