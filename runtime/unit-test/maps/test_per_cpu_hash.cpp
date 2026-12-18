#include "catch2/catch_message.hpp"
#include "../common_def.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <bpf_map/userspace/per_cpu_hash_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <bpf_map/map_common_def.hpp>
#include "catch2/internal/catch_run_context.hpp"
#include <algorithm>
#include <random>
#include <tuple>
#include <handler/map_handler.hpp>
#include "linux/bpf.h"

using namespace boost::interprocess;
using namespace bpftime;

static const test_shm_name SHM_NAME("BPFTIME_PER_CPU_HASH_SHM");

TEST_CASE("Test basic operations of hash map")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	const auto cpus = allowed_test_cpus();
	REQUIRE_FALSE(cpus.empty());
	uint32_t ncpu = std::max<uint32_t>(online_cpu_count(), static_cast<uint32_t>(cpus.back() + 1));
	std::mt19937 gen;
	gen.seed(Catch::rngSeed());
	// Since this is a hash map, so we generate something randomly as keys
	std::uniform_int_distribution<uint32_t> rand(0, UINT32_MAX);
	std::vector<uint32_t> keys;
	for (int i = 0; i < 100; i++) {
		auto x = rand(gen);
		while (std::find(keys.begin(), keys.end(), x) != keys.end())
			x = rand(gen);
		keys.push_back(x);
	}

	SECTION("Test writing from helpers, and read from userspace")
	{
		per_cpu_hash_map_impl map(mem, 4, 8, 1024, ncpu);
		for (uint32_t j : cpus) {
			ensure_on_certain_cpu<void>((int)j, [&]() {
				for (uint32_t i = 0; i < 100; i++) {
					uint64_t val =
						(((uint64_t)keys[i]) << 32) | j;
					INFO("Set index " << keys[i] << " cpu "
							  << j << " to "
							  << val);
					REQUIRE(map.elem_update(&keys[i], &val,
								0) == 0);
				}
			});
		}
		for (uint32_t i = 0; i < 100; i++) {
			uint64_t *p =
				(uint64_t *)map.elem_lookup_userspace(&keys[i]);
			// Verify every value column independently of which CPUs
			// this container lets us pin to: pinnable CPUs hold the
			// helper-written value, every other column stays zero.
			for (uint32_t j = 0; j < ncpu; ++j) {
				uint64_t expected =
					(std::find(cpus.begin(), cpus.end(),
						   static_cast<int>(j)) !=
					 cpus.end())
					? ((((uint64_t)keys[i]) << 32) | j)
					: 0;
				REQUIRE(p[j] == expected);
			}
		}
	}

	SECTION("Test writing from userspace, and reading & updating from helpers")
	{
		per_cpu_hash_map_impl map(mem, 4, 8, 1024, ncpu);
		std::vector<uint64_t> buf(ncpu);
		for (uint32_t j : cpus) {
			buf[j] = j;
		}
		uint32_t dummy = 0xabcdef;
		REQUIRE(map.elem_update_userspace(&dummy, buf.data(), 0) == 0);
		// Update from helpers
		for (uint32_t i : cpus) {
			ensure_on_certain_cpu<void>((int)i, [&]() {
				auto valuep =
					(uint64_t *)map.elem_lookup(&dummy);
				REQUIRE(valuep != nullptr);
				auto value = *valuep;
				value |= (value << 32);
				REQUIRE(map.elem_update(&dummy, &value, 0) ==
					0);
			});
		}
		// Read from helpers, in reverse affinity order.
		for (auto it = cpus.rbegin(); it != cpus.rend(); ++it) {
			uint32_t i = (uint32_t)*it;
			ensure_on_certain_cpu<void>((int)i, [&]() {
				auto valuep =
					(uint64_t *)map.elem_lookup(&dummy);
				REQUIRE(valuep != nullptr);
				auto value = *valuep;
				uint64_t a = value >> 32;
				uint64_t b = (value << 32) >> 32;
				REQUIRE(a == b);
			});
		}
	}
}

TEST_CASE("Per-CPU hash helper flags preserve conditional update semantics",
	  "[maps][percpu_hash][update_flags]")
{
	const test_shm_name shm_name("BPFTIME_PER_CPU_HASH_FLAGS_SHM");
	shm_remove remover(shm_name);
	managed_shared_memory mem(create_only, shm_name,
				 20 << 20);
	per_cpu_hash_map_impl map(mem, sizeof(uint32_t), sizeof(uint64_t), 1);
	uint32_t key = 1, missing = 2;
	uint64_t replacement = 22;
	std::vector<uint64_t> values(map.getncpu(), 11);
	REQUIRE(map.elem_update_userspace(&key, values.data(), 0) == 0);
	// The common flag validator reserves the high bits for custom operations;
	// they must not bypass BPF_NOEXIST/BPF_EXIST in the low 32 bits.
	for (uint64_t custom : { 0ULL, 1ULL << 32 }) {
		errno = 0;
		REQUIRE(map.elem_update(&key, &replacement, custom | 1) == -1);
		REQUIRE(errno == EEXIST);
		auto *stored = static_cast<uint64_t *>(map.elem_lookup_userspace(&key));
		REQUIRE(stored != nullptr);
		REQUIRE(std::equal(values.begin(), values.end(), stored));
		errno = 0;
		REQUIRE(map.elem_update(&missing, &replacement, custom | 2) == -1);
		REQUIRE(errno == ENOENT);
	}
	errno = 0;
	REQUIRE(map.elem_update(&missing, &replacement, 0) == -1);
	REQUIRE(errno == E2BIG);
	REQUIRE(map.elem_delete(&key) == 0);
	REQUIRE(map.elem_lookup_userspace(&key) == nullptr);
	REQUIRE(map.elem_lookup(&key) == nullptr);
	errno = 0;
	REQUIRE(map.elem_delete(&key) == -1);
	REQUIRE(errno == ENOENT);
	REQUIRE(map.elem_update(&missing, &replacement, 1) == 0);
}

TEST_CASE("LRU per-CPU maps preserve CPU slices while evicting cold keys",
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
	REQUIRE(map.map_update_elem(&hot, values.data(), BPF_NOEXIST, true) == -1);
	REQUIRE(errno == EEXIST);
	REQUIRE(map.map_update_elem(&fresh, values.data(), BPF_EXIST, true) == -1);
	REQUIRE(errno == ENOENT);
	REQUIRE(map.map_update_elem(&cold, values.data(), BPF_ANY, true) == 0);
	const uint8_t replacement[3] = {4, 5, 6}, zero[3] = {};
	ensure_on_certain_cpu<void>(sched_getcpu(), [&] {
		int cpu = my_sched_getcpu();
		REQUIRE(cpu >= 0);
		REQUIRE(size_t(cpu) < ncpu);
		REQUIRE(map.map_update_elem(&hot, replacement, BPF_EXIST) == 0);
		// Syscall reads preserve the helper-side recency order.
		REQUIRE(map.map_lookup_elem(&cold, true) != nullptr);
		errno = EDOM;
		REQUIRE(map.map_update_elem(&fresh, replacement, BPF_NOEXIST) == 0);
		REQUIRE(errno == EDOM);
		REQUIRE(map.map_lookup_elem(&cold, true) == nullptr);
		REQUIRE(errno == ENOENT);
		auto *slots = static_cast<const uint8_t *>(map.map_lookup_elem(&fresh, true));
		REQUIRE(slots != nullptr);
		for (size_t i = 0; i < ncpu; ++i)
			REQUIRE(std::memcmp(slots + i * 8,
				i == size_t(cpu) ? replacement : zero, 3) == 0);
	});
	REQUIRE(map.map_lookup_and_delete_elem(&hot, out.data(), true) == 0);
	REQUIRE(map.map_lookup_elem(&hot, true) == nullptr);
	REQUIRE(map.map_delete_elem(&hot, true) == -1);
	REQUIRE(errno == ENOENT);
	size_t free_memory = mem.get_free_memory();
	for (uint32_t key = 4; key < 2000; ++key)
		REQUIRE(map.map_update_elem(&key, values.data(), BPF_ANY, true) == 0);
	REQUIRE(mem.get_free_memory() == free_memory);
	uint32_t key;
	REQUIRE(map.bpf_map_get_next_key(nullptr, &key, true) == 0);
	REQUIRE(map.bpf_map_get_next_key(&key, &key, true) == 0);
	REQUIRE(map.bpf_map_get_next_key(&key, &key, true) == -1);
	REQUIRE(errno == ENOENT);
	map.map_free(mem);
}

TEST_CASE("LRU per-CPU syscall modes and creation bounds", "[maps][lru_percpu]")
{
	shm_remove remover("BPFTIME_LRU_PERCPU_MODES_" + std::to_string(getpid()));
	managed_shared_memory mem(create_only, remover.filename.c_str(), 2 << 20);
	uint32_t key = 1, next;
	uint64_t value = 42;
	for (uint64_t mode : {BPF_F_RDONLY, BPF_F_WRONLY}) {
		bpf_map_handler map(0, BPF_MAP_TYPE_LRU_PERCPU_HASH, 4, 8, 2, mode,
				    "mode", mem);
		REQUIRE(map.map_init(mem) == 0);
		std::vector<uint64_t> values(map.get_userspace_value_size() / 8, value);
		REQUIRE(map.map_update_elem(&key, &value, BPF_ANY) == 0);
		REQUIRE(map.map_lookup_elem(&key) != nullptr);
		bool readonly = mode == BPF_F_RDONLY;
		REQUIRE((map.map_lookup_elem(&key, true) != nullptr) == readonly);
		if (!readonly) REQUIRE(errno == EPERM);
		REQUIRE(map.bpf_map_get_next_key(nullptr, &next, true) == (readonly ? 0 : -1));
		if (!readonly) REQUIRE(errno == EPERM);
		REQUIRE(map.map_update_elem(&key, values.data(), BPF_ANY, true) == (readonly ? -1 : 0));
		if (readonly) REQUIRE(errno == EPERM);
		REQUIRE(map.map_lookup_and_delete_elem(&key, values.data(), true) == -1);
		REQUIRE(errno == EPERM);
		REQUIRE(map.map_delete_elem(&key, true) == (readonly ? -1 : 0));
		if (readonly) REQUIRE(errno == EPERM);
		REQUIRE(map.map_update_elem(&key, &value, BPF_ANY) == 0);
		REQUIRE(map.map_delete_elem(&key) == 0);
		map.map_free(mem);
	}
	for (auto [size, flags, expected] : {
		std::tuple<uint32_t, uint64_t, int>{UINT32_MAX, 0, -E2BIG},
		{uint32_t(getpagesize() > 32768 ? getpagesize() : 32768) + 1, 0, -E2BIG},
		{8, BPF_F_NO_PREALLOC, -524},
		{8, BPF_F_NO_COMMON_LRU, -ENOTSUP},
		{8, BPF_F_RDONLY | BPF_F_WRONLY, -EINVAL},
		{8, BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG, -EINVAL}}) {
		bpf_map_handler map(0, BPF_MAP_TYPE_LRU_PERCPU_HASH, 4, size, 2,
				    flags, "invalid", mem);
		REQUIRE(map.map_init(mem) == expected);
	}
}

TEST_CASE("per-CPU hash lookup_and_delete clamps copy to ncpu when slots > ncpu",
	  "[maps][per_cpu_hash]")
{
	shm_remove remover("BPFTIME_PERCPU_SLOTS_" + std::to_string(getpid()));
	managed_shared_memory mem(create_only, remover.filename.c_str(), 1 << 20);
	per_cpu_hash_map_impl map(mem, sizeof(uint32_t), sizeof(uint64_t), 16, 4, 8);
	uint32_t key = 7;
	uint64_t in[4] = { 11, 22, 33, 44 }, out[5] = { 0, 0, 0, 0, 0xdeadbeefcafeULL };
	REQUIRE(map.elem_update_userspace(&key, in, BPF_ANY) == 0);
	REQUIRE(map.lookup_and_delete_userspace(&key, out) == 0);
	REQUIRE(std::memcmp(out, in, sizeof(in)) == 0);
	REQUIRE(out[4] == 0xdeadbeefcafeULL);
	REQUIRE(map.elem_lookup_userspace(&key) == nullptr);
}
