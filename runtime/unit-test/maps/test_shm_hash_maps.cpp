/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "unit-test/common_def.hpp"
#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <array>
#include <cstdint>
#include <linux/bpf.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static const test_shm_name SHM_NAME("my_shm_maps_test");
static const char *HANDLER_NAME = "my_handler";
using namespace bpftime;

static void test_insert_map(int fd)
{
	const int map_handler=fd;
	for (int i = 0; i < 100; i++) {
		uint32_t key = i;
		uint64_t value = (((uint64_t)key) << 32) | 0xffffffff;
		bpftime_map_update_elem_with_origin(map_handler, &key, &value, 0, false);
	}
}

static void test_lookup_map(int fd)
{
	const int map_handler=fd;
	for (int i = 0; i < 100; i++) {
		uint32_t key = i;
		auto val = *(uint64_t *)(bpftime_map_lookup_elem_with_origin(map_handler, &key, false));
		REQUIRE(val == ((((uint64_t)key) << 32) | 0xffffffff));
	}
}

static void test_delete_map(int fd)
{
	const int map_handler=fd;
	for (int i = 0; i < 100; i++) {
		uint64_t key = i;
		bpftime_map_delete_elem_with_origin(map_handler, &key, false);
	}
}

static void test_get_next_element(int fd)
{
	const int map_handler=fd;
	uint32_t key = 0;
	uint32_t next_key = 0;
	while (bpftime_map_get_next_key(map_handler,&key,&next_key) == 0) {
		key = next_key;
	}
}

static void handle_sub_process()
{
	bpftime_destroy_global_shm();bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);bpftime_close(2);
	test_lookup_map(1);
	test_lookup_map(3);
	test_get_next_element(1);
	test_get_next_element(3);
	test_delete_map(1);
	test_delete_map(3);
	bpftime_close(1);bpftime_close(3);_exit(0);
}

TEST_CASE("Test shm hash maps with sub process")
{
	test_global_shm fixture(SHM_NAME);
	const int fd1=bpftime_maps_create(1,"fd1",{.type=int(1),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(1024),.flags=0}); REQUIRE(fd1==1);const int fd2=bpftime_maps_create(2,"fd2",{.type=int(1),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(1024),.flags=0}); REQUIRE(fd2==2);const int fd3=bpftime_maps_create(3,"fd3",{.type=int(2),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(1024),.flags=0}); REQUIRE(fd3==3);test_insert_map(1);
	test_insert_map(3);
	test_get_next_element(1);
	test_get_next_element(3);
	// test lookup
	test_lookup_map(1);
	test_lookup_map(3);
	int pid = fork();
	if (pid == 0) {
		handle_sub_process();
	} else {
		int status;
		int ret = waitpid(pid, &status, 0);
		REQUIRE(ret != -1);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		REQUIRE(bpftime_next_live(0)<0);
	}
}

TEST_CASE("Hash maps with colliding public names remain independent",
	  "[maps][map_name]")
{
	static const char *collision_shm_name =
		"bpftime_map_name_collision_test";
	test_global_shm fixture(collision_shm_name);
	bpf_map_attr attr{
		.type = BPF_MAP_TYPE_HASH,
		.key_size = sizeof(uint32_t),
		.value_size = sizeof(uint64_t),
		.max_ents = 16,
	};
	/* The first pair models two kernel-truncated names; the remaining pairs
	 * cover identical short names and anonymous public names.
	 */
	constexpr std::array<const char *, 6> names = {
		"libc_malloc_cal", "libc_malloc_cal", "same", "same", "", ""
	};
	std::array<uint64_t, names.size()> expected_values{};
	const uint32_t key = 1;

	for (std::size_t i = 0; i < names.size(); i++) {
		const int fd = static_cast<int>(i + 1);
		int map=bpftime_maps_create(fd,names[i],attr);
        REQUIRE(map==fd);
        REQUIRE(std::string(bpftime_handler_name(fd))==names[i]);
        expected_values[i] = 100 + i;
		REQUIRE(bpftime_map_update_elem_with_origin(map, &key, &expected_values[i], BPF_ANY, false) == 0);
	}

	for (std::size_t i = 0; i < names.size(); i++) {
		int map=i+1;
		auto *value = static_cast<const uint64_t *>(
			bpftime_map_lookup_elem_with_origin(map, &key, false));
		REQUIRE(value != nullptr);
		REQUIRE(*value == expected_values[i]);
	}

	constexpr int source_fd = 1;
	constexpr int duplicate_fd = 7;
	int shared_map=bpftime_maps_dup(source_fd,duplicate_fd);
    REQUIRE(shared_map==duplicate_fd);
    auto *first=bpftime_map_storage(source_fd);
    REQUIRE(first==bpftime_map_storage(shared_map));
    bpftime_close(source_fd);
    auto *shared_value =
		static_cast<const uint64_t *>(bpftime_map_lookup_elem_with_origin(shared_map, &key, false));
	REQUIRE(shared_value != nullptr);
	REQUIRE(*shared_value == expected_values[0]);

	bpftime_close(duplicate_fd);int independent_peer=2;
	auto *peer_value = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem_with_origin(independent_peer, &key, false));
	REQUIRE(peer_value != nullptr);
	REQUIRE(*peer_value == expected_values[1]);

	for(int fd=2;fd<=6;fd++)bpftime_close(fd);
    REQUIRE(bpftime_maps_create(1,"again",attr)==1);
    REQUIRE(bpftime_map_storage(1)==first);
}
