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

using namespace boost::interprocess;
using namespace bpftime;

static const char *SHM_NAME = "BPFTIME_PER_CPU_HASH_SHM";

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
	shm_remove remover("BPFTIME_PER_CPU_HASH_FLAGS_SHM");
	managed_shared_memory mem(create_only, "BPFTIME_PER_CPU_HASH_FLAGS_SHM",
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
