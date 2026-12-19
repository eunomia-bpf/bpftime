/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime project
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include "catch2/catch_message.hpp"
#include <bpf_map/bpftime_hash_map.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include "../common_def.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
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

size_t lru_count(lru_hash_map_impl &m)
{
	uint32_t cur = 0;
	if (m.map_get_next_key(nullptr, &cur) != 0)
		return 0;
	size_t n = 1;
	while (m.map_get_next_key(&cur, &cur) == 0)
		++n;
	return n;
}
} // namespace

TEST_CASE("LRU CLOCK steady-state eviction and large inline keys",
	  "[lru_hash][evict]")
{
	const test_shm_name shm_name("LRUClockLargeShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 8 << 20);
	constexpr size_t cap = 8192, extra = 2048;
	lru_hash_map_impl m(shm, cap, sizeof(uint32_t), sizeof(uint64_t));
	uint64_t v = 1;
	for (uint32_t k = 0; k < cap; ++k)
		REQUIRE(m.elem_update(&k, &v, BPF_NOEXIST) == 0);
	for (uint32_t k = cap; k < cap + extra; ++k)
		REQUIRE(m.elem_update(&k, &v, BPF_NOEXIST) == 0);
	REQUIRE(lru_count(m) == cap);
	for (uint32_t k = cap; k < cap + extra; ++k)
		REQUIRE(m.elem_lookup(&k) != nullptr);

	// Keys > 64 bytes evict cleanly without heap allocation.
	constexpr size_t large_key_size = 96;
	lru_hash_map_impl big_map(shm, 4, large_key_size, sizeof(uint64_t));
	auto make_key = [](uint64_t id) {
		std::array<uint8_t, large_key_size> k{};
		std::memcpy(k.data(), &id, sizeof(id));
		k[large_key_size - 1] = static_cast<uint8_t>(id ^ 0x5a);
		return k;
	};
	for (uint64_t i = 0; i < 6; ++i) {
		auto k = make_key(i);
		uint64_t val = i * 100 + 7;
		REQUIRE(big_map.elem_update(k.data(), &val, BPF_NOEXIST) == 0);
	}
	auto k0 = make_key(0), k5 = make_key(5);
	REQUIRE(big_map.elem_lookup(k0.data()) == nullptr);
	void *found = big_map.elem_lookup(k5.data());
	REQUIRE(found != nullptr);
	REQUIRE(*static_cast<uint64_t *>(found) == 507);
}

TEST_CASE("LRU CLOCK hot-key survival under cold streaming",
	  "[lru_hash][retouch]")
{
	constexpr size_t cap = 4096, hot = 512, cold_inserts = 20000;
	auto run = [](bool retouch) -> size_t {
		const test_shm_name shm_name(
			retouch ? "LRUClockHotRetouchShm" :
				  "LRUClockHotControlShm");
		shm_cleanup cleanup(shm_name);
		managed_shared_memory shm(create_only, shm_name, 4 << 20);
		lru_hash_map_impl m(shm, cap, sizeof(uint32_t),
				    sizeof(uint64_t));
		uint64_t v = 1;
		for (uint32_t k = 0; k < cap; ++k)
			REQUIRE(m.elem_update(&k, &v, BPF_NOEXIST) == 0);
		for (uint32_t n = 0; n < cold_inserts; ++n) {
			if (retouch && n % 64 == 0)
				for (uint32_t h = 0; h < hot; ++h)
					(void)m.elem_lookup(&h);
			uint32_t k = cap + n;
			REQUIRE(m.elem_update(&k, &v, BPF_NOEXIST) == 0);
		}
		size_t survivors = 0;
		for (uint32_t h = 0; h < hot; ++h)
			if (m.elem_lookup(&h) != nullptr)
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
		const test_shm_name shm_name("LRUClockLeakShm");
		shm_cleanup cleanup(shm_name);
		managed_shared_memory shm(create_only, shm_name, 2 << 20);
		const long page = sysconf(_SC_PAGESIZE);
		const size_t val_sz = (size_t)page * 2;
		auto *m = shm.construct<basic_bpftime_hash_map<true>>(
			"lru")(shm, cap, sizeof(uint32_t), val_sz);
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
				(void)m->upsert(&k, buf, 0, true, 0, val_sz);
				_exit(0);
			}
			int st = 0;
			REQUIRE(waitpid(c, &st, 0) == c);
			REQUIRE(WIFSIGNALED(st));
		}
		REQUIRE(m->get_elem_count() == cap);
		uint32_t extra = (uint32_t)cap;
		uint64_t good = 42;
		errno = EDOM;
		REQUIRE(m->upsert(&extra, &good, 0, true, 0, val_sz) ==
			-ENOMEM);
		REQUIRE(errno == EDOM);
		REQUIRE(munmap(buf, val_sz) == 0);
	}
}
#endif

TEST_CASE("LRU CLOCK eviction succeeds while lookups re-set reference flags",
	  "[lru_hash][capacity]")
{
	const test_shm_name shm_name("LRUClockConcurrentTouchShm");
	shm_cleanup cleanup(shm_name);
	managed_shared_memory shm(create_only, shm_name, 1024 * 1024);
	for (uint32_t cap : { 1U, 2U }) {
		lru_hash_map_impl m(shm, cap, sizeof(uint32_t), sizeof(uint64_t));
		uint64_t v = 1;
		for (uint32_t k = 0; k < cap; ++k)
			REQUIRE(m.elem_update(&k, &v, BPF_ANY) == 0);
		std::atomic<uint32_t> last{ cap - 1 };
		std::atomic<bool> stop{ false };
		std::thread toucher([&] {
			while (!stop.load(std::memory_order_relaxed))
				for (uint32_t d = 0, l = last.load(); d < cap; ++d) {
					uint32_t k = l - d;
					(void)m.elem_lookup(&k);
				}
		});
		size_t failed = 0;
		for (uint32_t k = cap; k < cap + 200000; ++k) {
			failed += m.elem_update(&k, &v, BPF_ANY) != 0;
			last.store(k, std::memory_order_relaxed);
		}
		stop = true;
		toucher.join();
		INFO("capacity " << cap);
		REQUIRE(failed == 0);
	}
}
