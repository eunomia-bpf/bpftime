#include "catch2/catch_message.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <bpf_map/userspace/per_cpu_array_map.hpp>
#include <bpf_map/userspace/per_cpu_hash_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <sched.h>
#include <unistd.h>
#include <algorithm>
#include <vector>
#include <bpf_map/map_common_def.hpp>
#include "../common_def.hpp"

using namespace boost::interprocess;
using namespace bpftime;

static const std::string SHM_NAME_storage = test_shm_name("_PER_CPU_ARRAY_SHM");
static const char *SHM_NAME = SHM_NAME_storage.c_str();

TEST_CASE("Test basic operations of array map")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	const auto cpus = allowed_test_cpus();
	REQUIRE_FALSE(cpus.empty());
	uint32_t ncpu = std::max<uint32_t>(online_cpu_count(), static_cast<uint32_t>(cpus.back() + 1));

	SECTION("Test writing from helpers, and read from userspace")
	{
		per_cpu_array_map_impl map(mem, 8, 10, ncpu);
		for (uint32_t j : cpus) {
			ensure_on_certain_cpu<void>((int)j, [&]() {
				for (uint32_t i = 0; i < 10; i++) {
					uint64_t val =
						(((uint64_t)i) << 32) | j;
					INFO("Set index " << i << " cpu " << j
							  << " to " << val);
					REQUIRE(map.elem_update(&i, &val, 0) ==
						0);
				}
			});
		}
		for (uint32_t i = 0; i < 10; i++) {
			uint64_t *p = (uint64_t *)map.elem_lookup_userspace(&i);
			// Verify every value column independently of which CPUs
			// this container lets us pin to: pinnable CPUs hold the
			// helper-written value, every other column stays zero.
			for (uint32_t j = 0; j < ncpu; ++j) {
				uint64_t expected =
					(std::find(cpus.begin(), cpus.end(),
						   static_cast<int>(j)) !=
					 cpus.end())
					? ((((uint64_t)i) << 32) | j)
					: 0;
				REQUIRE(p[j] == expected);
			}
		}
	}

	SECTION("Test writing from userspace, and reading & updating from helpers")
	{
		per_cpu_array_map_impl map(mem, 8, 1, ncpu);
		std::vector<uint64_t> buf(ncpu);
		for (uint32_t j : cpus) {
			buf[j] = j;
		}
		uint32_t zero = 0;
		REQUIRE(map.elem_update_userspace(&zero, buf.data(), 0) == 0);
		// Update from helpers
		for (uint32_t i : cpus) {
			ensure_on_certain_cpu<void>((int)i, [&]() {
				auto valuep =
					(uint64_t *)map.elem_lookup(&zero);
				REQUIRE(valuep != nullptr);
				auto value = *valuep;
				value |= (value << 32);
				REQUIRE(map.elem_update(&zero, &value, 0) == 0);
			});
		}
		// Read from helpers, in reverse affinity order.
		for (auto it = cpus.rbegin(); it != cpus.rend(); ++it) {
			uint32_t i = (uint32_t)*it;
			ensure_on_certain_cpu<void>((int)i, [&]() {
				auto valuep =
					(uint64_t *)map.elem_lookup(&zero);
				REQUIRE(valuep != nullptr);
				auto value = *valuep;
				uint64_t a = value >> 32;
				uint64_t b = (value << 32) >> 32;
				REQUIRE(a == b);
			});
		}
	}
}

TEST_CASE("Per-CPU maps keep each CPU's value 8-byte aligned, as the bpf syscall does")
{
	const std::string shm_name_storage =
		test_shm_name("_PER_CPU_STRIDE_SHM");
	shm_remove remover(shm_name_storage.c_str());
	managed_shared_memory mem(create_only, shm_name_storage.c_str(),
				  1 << 20);
	// Three CPUs of a 4-byte value, each padded to 8 bytes.
	const uint32_t in[6] = { 10, 0, 11, 0, 12, 0 };
	uint32_t zero = 0;
	per_cpu_array_map_impl array(mem, 4, 1, 3);
	REQUIRE(array.elem_update_userspace(&zero, in, 0) == 0);
	auto *a = static_cast<const uint32_t *>(array.elem_lookup_userspace(&zero));
	REQUIRE((a != nullptr && a[0] == 10 && a[2] == 11 && a[4] == 12));
	per_cpu_hash_map_impl hash(mem, 4, 4, 1, 3);
	REQUIRE(hash.elem_update_userspace(&zero, in, 0) == 0);
	auto *h = static_cast<const uint32_t *>(hash.elem_lookup_userspace(&zero));
	REQUIRE((h != nullptr && h[0] == 10 && h[2] == 11 && h[4] == 12));
}
