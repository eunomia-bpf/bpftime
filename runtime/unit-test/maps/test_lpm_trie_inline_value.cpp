/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "robust_shm_mutex.hpp"
#include <bpftime_runtime_rs.h>
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "../common_def.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
#include <vector>

namespace
{
// LPM trie key layout, matching the kernel's bpf_lpm_trie_key.
struct bpf_lpm_trie_key {
	uint32_t prefixlen;
	uint8_t data[];
};


struct lpm_fixture {
	test_global_shm seg{"LPMInlineValueTestShm"};
    int trie;
    explicit lpm_fixture(size_t size) : trie(bpftime_maps_create(7,"trie",{.type=11,.key_size=8,.value_size=uint32_t(size),.max_ents=64,.flags=1})) { REQUIRE(trie==7); }
    std::vector<uint8_t> make_key(uint8_t a, uint8_t b, uint8_t c,
				      uint8_t d)
	{
		std::vector<uint8_t> storage(sizeof(bpf_lpm_trie_key) + 4, 0);
		auto *key =
			reinterpret_cast<bpf_lpm_trie_key *>(storage.data());
		key->prefixlen = 32;
		key->data[0] = a;
		key->data[1] = b;
		key->data[2] = c;
		key->data[3] = d;
		return storage;
	}
};

std::vector<uint8_t> pattern(size_t size, uint8_t seed)
{
	std::vector<uint8_t> value(size);
	for (size_t i = 0; i < size; ++i)
		value[i] = static_cast<uint8_t>(seed + static_cast<uint8_t>(i));
	return value;
}
} // namespace

TEST_CASE("LPM trie lookups of different keys stay distinct",
	  "[lpm_trie][value_lifetime]")
{
	for (size_t value_size : { size_t(1), size_t(256), size_t(2048) }) {
		lpm_fixture fixture(value_size);
		auto key1 = fixture.make_key(10, 0, 0, 1);
		auto key2 = fixture.make_key(10, 0, 0, 2);
		auto value1 = pattern(value_size, 7);
		auto value2 = pattern(value_size, 99);
		REQUIRE(bpftime_map_update_elem_with_origin(fixture.trie, key1.data(), value1.data(), 0, false) == 0);
		REQUIRE(bpftime_map_update_elem_with_origin(fixture.trie, key2.data(), value2.data(), 0, false) == 0);

		const void *first = bpftime_map_lookup_elem_with_origin(fixture.trie, key1.data(), false);
		const void *second = bpftime_map_lookup_elem_with_origin(fixture.trie, key2.data(), false);
		REQUIRE(first != nullptr);
		REQUIRE(second != nullptr);

		// The kernel keeps both results valid: a second lookup must not
		// clobber the first one.
		REQUIRE(first != second);
		REQUIRE(std::memcmp(first, value1.data(), value_size) == 0);
		REQUIRE(std::memcmp(second, value2.data(), value_size) == 0);
	}
}

TEST_CASE("LPM trie repeats a lookup at the same address",
	  "[lpm_trie][value_lifetime]")
{
	for (size_t value_size : { size_t(1), size_t(256), size_t(2048) }) {
		lpm_fixture fixture(value_size);
		auto key = fixture.make_key(10, 0, 0, 1);
		auto value = pattern(value_size, 31);
		REQUIRE(bpftime_map_update_elem_with_origin(fixture.trie, key.data(), value.data(), 0, false) == 0);

		const void *first = bpftime_map_lookup_elem_with_origin(fixture.trie, key.data(), false);
		const void *second = bpftime_map_lookup_elem_with_origin(fixture.trie, key.data(), false);
		REQUIRE(first != nullptr);
		REQUIRE(second != nullptr);
		REQUIRE(first == second);
		REQUIRE(std::memcmp(second, value.data(), value_size) == 0);

		// A hold on the result survives an update of the same key, as it
		// does in the kernel.
		const void *held = first;
		auto updated = pattern(value_size, 55);
		REQUIRE(bpftime_map_update_elem_with_origin(fixture.trie, key.data(), updated.data(), 0, false) == 0);
		REQUIRE(std::memcmp(held, updated.data(), value_size) == 0);
	}
}

TEST_CASE("LPM trie value pointers agree across threads",
	  "[lpm_trie][value_lifetime]")
{
	const size_t value_size = 64;
	lpm_fixture fixture(value_size);
	auto key = fixture.make_key(172, 16, 0, 1);
	auto value = pattern(value_size, 42);
	REQUIRE(bpftime_map_update_elem_with_origin(fixture.trie, key.data(), value.data(), 0, false) == 0);

	const void *worker_pointer = nullptr;
	std::thread worker([&]() {
		worker_pointer = bpftime_map_lookup_elem_with_origin(fixture.trie, key.data(), false);
	});
	const void *main_pointer = bpftime_map_lookup_elem_with_origin(fixture.trie, key.data(), false);
	worker.join();

	// One value has one address, whichever thread looks it up, and it
	// outlives the thread that did.
	REQUIRE(worker_pointer != nullptr);
	REQUIRE(main_pointer != nullptr);
	REQUIRE(worker_pointer == main_pointer);
	REQUIRE(std::memcmp(main_pointer, value.data(), value_size) == 0);
}

TEST_CASE("LPM trie updates succeed after creator managed_shared_memory handle is gone",
	  "[lpm_trie][shm_lifetime]")
{
	const std::string shm_name =
		"LPMCrossHandleTestShm-" + std::to_string(getpid());
	test_global_shm fixture(shm_name.c_str());
    REQUIRE(bpftime_maps_create(7,"trie",{.type=11,.key_size=8,.value_size=32,.max_ents=64,.flags=1})==7);
    bpftime_destroy_global_shm();
    // Clobber stack memory before re-opening in a child process.
	volatile uint8_t clobber[512];
	std::memset(const_cast<uint8_t *>(clobber), 0xA5, sizeof(clobber));

	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		alarm(2);
		bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_OPEN_ONLY);
        const int trie=7;
        if(!bpftime_is_map_fd(trie)) _exit(2);
		std::vector<uint8_t> key_buf(sizeof(bpf_lpm_trie_key) + 4, 0);
		auto *key =
			reinterpret_cast<bpf_lpm_trie_key *>(key_buf.data());
		key->prefixlen = 24;
		key->data[0] = 192;
		key->data[1] = 168;
		key->data[2] = 1;
		auto val = pattern(32, 17);
		if (bpftime_map_update_elem_with_origin(trie, key, val.data(), 0, false) != 0)
			_exit(3);
		void *found = bpftime_runtime_rs_lpm_lookup(bpftime_map_storage(trie),
							    key, nullptr);
		if (!found || std::memcmp(found, val.data(), 32) != 0)
			_exit(4);
		_exit(0);
	}
	int status = 0;
	while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
	}
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}
