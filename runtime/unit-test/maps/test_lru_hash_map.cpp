/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime project
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include "catch2/catch_message.hpp"
#include "../common_def.hpp"
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>
#include "linux/bpf.h"
#if defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace bpftime;

namespace
{
size_t lru_count(int m)
{
	uint32_t cur = 0;
	if (bpftime_map_get_next_key(m,nullptr,&cur) != 0)
		return 0;
	size_t n = 1;
	while (bpftime_map_get_next_key(m,&cur,&cur) == 0)
		++n;
	return n;
}
} // namespace

TEST_CASE("LRU CLOCK steady-state eviction and large inline keys",
	  "[lru_hash][evict]")
{
	test_global_shm shm("LRUClockLargeShm");
	constexpr size_t cap = 8192, extra = 2048;
	const int m=bpftime_maps_create(7,"m",{.type=int(9),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(cap),.flags=0}); REQUIRE(m==7);
	uint64_t v = 1;
	for (uint32_t k = 0; k < cap; ++k)
		REQUIRE(bpftime_map_update_elem_with_origin(m, &k, &v, BPF_NOEXIST, false) == 0);
	for (uint32_t k = cap; k < cap + extra; ++k)
		REQUIRE(bpftime_map_update_elem_with_origin(m, &k, &v, BPF_NOEXIST, false) == 0);
	REQUIRE(lru_count(m) == cap);
	for (uint32_t k = cap; k < cap + extra; ++k)
		REQUIRE(bpftime_map_lookup_elem_with_origin(m, &k, false) != nullptr);

	// Keys > 64 bytes evict cleanly without heap allocation.
	constexpr size_t large_key_size = 96;
	const int big_map=bpftime_maps_create(8,"big_map",{.type=int(9),.key_size=uint32_t(large_key_size),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(4),.flags=0}); REQUIRE(big_map==8);
	auto make_key = [](uint64_t id) {
		std::array<uint8_t, large_key_size> k{};
		std::memcpy(k.data(), &id, sizeof(id));
		k[large_key_size - 1] = static_cast<uint8_t>(id ^ 0x5a);
		return k;
	};
	for (uint64_t i = 0; i < 6; ++i) {
		auto k = make_key(i);
		uint64_t val = i * 100 + 7;
		REQUIRE(bpftime_map_update_elem_with_origin(big_map, k.data(), &val, BPF_NOEXIST, false) == 0);
	}
	auto k0 = make_key(0), k5 = make_key(5);
	REQUIRE(bpftime_map_lookup_elem_with_origin(big_map, k0.data(), false) == nullptr);
	const void *found = bpftime_map_lookup_elem_with_origin(big_map, k5.data(), false);
	REQUIRE(found != nullptr);
	REQUIRE(*static_cast<const uint64_t *>(found) == 507);
}

TEST_CASE("LRU CLOCK hot-key survival under cold streaming",
	  "[lru_hash][retouch]")
{
	constexpr size_t cap = 4096, hot = 512, cold_inserts = 20000;
	auto run = [](bool retouch) -> size_t {
		test_global_shm shm(
			retouch ? "LRUClockHotRetouchShm" :
				  "LRUClockHotControlShm");
		const int m=bpftime_maps_create(7,"m",{.type=int(9),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(cap),.flags=0}); REQUIRE(m==7);
		uint64_t v = 1;
		for (uint32_t k = 0; k < cap; ++k)
			REQUIRE(bpftime_map_update_elem_with_origin(m, &k, &v, BPF_NOEXIST, false) == 0);
		for (uint32_t n = 0; n < cold_inserts; ++n) {
			if (retouch && n % 64 == 0)
				for (uint32_t h = 0; h < hot; ++h)
					(void)bpftime_map_lookup_elem_with_origin(m, &h, false);
			uint32_t k = cap + n;
			REQUIRE(bpftime_map_update_elem_with_origin(m, &k, &v, BPF_NOEXIST, false) == 0);
		}
		size_t survivors = 0;
		for (uint32_t h = 0; h < hot; ++h)
			if (bpftime_map_lookup_elem_with_origin(m, &h, false) != nullptr)
				++survivors;
		return survivors;
	};
	REQUIRE(run(true) == hot);
	REQUIRE(run(false) < hot);
}

#if defined(__linux__)
// Every slot leaked WRITING by a dead writer: eviction completes one bounded
// revolution and fails ENOMEM instead of hanging.
TEST_CASE("LRU CLOCK eviction fails ENOMEM on a fully leaked slot pool",
	  "[lru_hash][dead_owner]")
{
	for (size_t cap : { (size_t)1, (size_t)65 }) {
		test_global_shm shm("LRUClockLeakShm");
		const long page = sysconf(_SC_PAGESIZE);
		const size_t val_sz = (size_t)page * 2;
		const int m=bpftime_maps_create(7,"m",{.type=int(9),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(val_sz),.max_ents=uint32_t(cap),.flags=0}); REQUIRE(m==7);
		void *buf = mmap(nullptr, val_sz, PROT_READ | PROT_WRITE,
				 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		REQUIRE(buf != MAP_FAILED);
		REQUIRE(mprotect(static_cast<uint8_t *>(buf) + page,
				 (size_t)page, PROT_NONE) == 0);
		for (uint32_t k = 0; k < cap; ++k) {
			pid_t c = fork();
			REQUIRE(c >= 0);
			if (c == 0) {
				std::signal(SIGSEGV, SIG_DFL);
				(void)bpftime_map_update_elem_with_origin(m, &k, buf, 0, true);
				_exit(0);
			}
			int st = 0;
			REQUIRE(waitpid(c, &st, 0) == c);
			REQUIRE(WIFSIGNALED(st));
		}
		REQUIRE(bpftime_rs_hash_count(bpftime_map_storage(m)) == cap);
		uint32_t extra = (uint32_t)cap;
		uint64_t good = 42;
		errno = EDOM;
		REQUIRE(bpftime_map_update_elem_with_origin(m, &extra, &good, 0, true) == -ENOMEM);
		REQUIRE(errno == EDOM);
		REQUIRE(munmap(buf, val_sz) == 0);
	}
}
#endif

TEST_CASE("LRU CLOCK eviction succeeds while lookups re-set reference flags",
	  "[lru_hash][capacity]")
{
	test_global_shm shm("LRUClockConcurrentTouchShm");
	for (uint32_t cap : { 1U, 2U }) {
		const int m=bpftime_maps_create(7,"m",{.type=int(9),.key_size=uint32_t(sizeof(uint32_t)),.value_size=uint32_t(sizeof(uint64_t)),.max_ents=uint32_t(cap),.flags=0}); REQUIRE(m==7);
		uint64_t v = 1;
		for (uint32_t k = 0; k < cap; ++k)
			REQUIRE(bpftime_map_update_elem_with_origin(m, &k, &v, BPF_ANY, false) == 0);
		std::atomic<uint32_t> last{ cap - 1 };
		std::atomic<bool> stop{ false };
		std::thread toucher([&] {
			while (!stop.load(std::memory_order_relaxed))
				for (uint32_t d = 0, l = last.load(); d < cap; ++d) {
					uint32_t k = l - d;
					(void)bpftime_map_lookup_elem_with_origin(m, &k, false);
				}
		});
		size_t failed = 0;
		for (uint32_t k = cap; k < cap + 200000; ++k) {
			failed += bpftime_map_update_elem_with_origin(m, &k, &v, BPF_ANY, false) != 0;
			last.store(k, std::memory_order_relaxed);
		}
		stop = true;
		toucher.join();
		INFO("capacity " << cap);
		REQUIRE(failed == 0);
	}
}
