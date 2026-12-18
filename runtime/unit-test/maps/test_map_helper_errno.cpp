/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * The BPF-program-visible map helper return code. The kernel's
 * bpf_map_*_elem helpers return 0 or a negative errno value, and programs
 * branch on -EEXIST/-ENOENT/-E2BIG, so the adapter must translate the
 * backends' -1 + host-errno convention at the helper boundary. The
 * syscall-facing shims keep -1 + errno and are covered by
 * test_map_syscall_semantics.cpp.
 */
#include "catch2/catch_test_macros.hpp"
#include "linux/bpf.h"
#include "unit-test/common_def.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_helper_group.hpp"
#include "platform_utils.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

extern "C" {
uint64_t bpftime_map_lookup_elem_helper(uint64_t map, uint64_t key, uint64_t,
					uint64_t, uint64_t);
uint64_t bpftime_map_update_elem_helper(uint64_t map, uint64_t key,
					uint64_t value, uint64_t flags,
					uint64_t);
uint64_t bpftime_map_delete_elem_helper(uint64_t map, uint64_t key,
					uint64_t flags, uint64_t, uint64_t);
uint64_t bpftime_map_push_elem_helper(uint64_t map, uint64_t value,
				      uint64_t flags, uint64_t, uint64_t);
uint64_t bpftime_map_pop_elem_helper(uint64_t map, uint64_t value, uint64_t,
				     uint64_t, uint64_t);
uint64_t bpftime_map_peek_elem_helper(uint64_t map, uint64_t value, uint64_t,
				      uint64_t, uint64_t);
uint64_t bpftime_map_lookup_percpu_elem_helper(uint64_t map, uint64_t key,
					       uint64_t cpu, uint64_t,
					       uint64_t);
}

using namespace boost::interprocess;
using namespace bpftime;

namespace
{
int64_t as_signed(uint64_t value)
{
	return (int64_t)value;
}
} // namespace

#if __linux__
TEST_CASE("map helpers report the kernel negative errno", "[map_helpers]")
{
	const test_shm_name shm_name("_MAP_HELPER_ERRNO_SHM");
	::shm_remove remover(shm_name);
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	constexpr int lru_hash_fd = 1401;
	REQUIRE(bpftime_maps_create(
			lru_hash_fd, "helper_errno_lru",
			bpf_map_attr{
				.type = (int)bpftime::bpf_map_type::
					BPF_MAP_TYPE_LRU_HASH,
				.key_size = sizeof(uint32_t),
				.value_size = sizeof(uint64_t),
				.max_ents = 2,
				.flags = 0 }) >= 0);

	// The helpers run inside bpftime_prog_exec, which holds the MPK write
	// window; calling them directly, the test opens that window itself.
	std::optional<shm_write_window_guard> shm_window(std::in_place);

	uint32_t key = 7;
	uint64_t value = 0x1122334455667788ULL;
	const uint64_t key_arg = (uint64_t)(uintptr_t)&key;
	const uint64_t value_arg = (uint64_t)(uintptr_t)&value;

	// Success is 0, not an errno.
	REQUIRE(bpftime_map_update_elem_helper(lru_hash_fd, key_arg, value_arg,
					       BPF_ANY, 0) == 0);

	// BPF_NOEXIST on an existing key: -EEXIST, the value a program tests
	// for to fall back to an update.
	REQUIRE(as_signed(bpftime_map_update_elem_helper(
			lru_hash_fd, key_arg, value_arg, BPF_NOEXIST, 0)) ==
		-EEXIST);

	// BPF_EXIST on an absent key: -ENOENT.
	uint32_t absent_key = 8;
	REQUIRE(as_signed(bpftime_map_update_elem_helper(
			lru_hash_fd, (uint64_t)(uintptr_t)&absent_key,
			value_arg, BPF_EXIST, 0)) == -ENOENT);

	// Deleting an absent key: -ENOENT.
	REQUIRE(as_signed(bpftime_map_delete_elem_helper(
			lru_hash_fd, (uint64_t)(uintptr_t)&absent_key, 0, 0,
			0)) == -ENOENT);

	// Deleting a present key succeeds.
	REQUIRE(bpftime_map_delete_elem_helper(lru_hash_fd, key_arg, 0, 0, 0) ==
		0);

	shm_window.reset();
	bpftime_destroy_global_shm();
}

// The other half of the contract: a helper runs inside an intercepted host
// function, so a backend's failure errno must not survive the helper's
// return. A host thread that had errno set before the helper (a common case:
// it is set by whatever the program was doing) must still see it after.
TEST_CASE("map helpers leave the host errno untouched", "[map_helpers]")
{
	const test_shm_name shm_name("_MAP_HELPER_HOST_ERRNO_SHM");
	::shm_remove remover(shm_name);
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	constexpr int hash_fd = 1402;
	constexpr int lru_hash_fd = 1403;
	for (auto [fd, type] :
	     { std::pair{ hash_fd, bpftime::bpf_map_type::BPF_MAP_TYPE_HASH },
	       std::pair{ lru_hash_fd,
			  bpftime::bpf_map_type::BPF_MAP_TYPE_LRU_HASH } }) {
		REQUIRE(bpftime_maps_create(
				fd, "helper_errno_lookup",
				bpf_map_attr{ .type = (int)type,
					      .key_size = sizeof(uint32_t),
					      .value_size = sizeof(uint64_t),
					      .max_ents = 2,
					      .flags = 0 }) >= 0);
		uint32_t absent_key = 9;
		errno = E2BIG;
		REQUIRE(bpftime_map_lookup_elem_helper(
				fd, (uint64_t)(uintptr_t)&absent_key, 0, 0,
				0) == 0);
		REQUIRE(errno == E2BIG);
	}

	constexpr int lru_errno_fd = 1411;
	REQUIRE(bpftime_maps_create(
			lru_errno_fd, "helper_host_errno_hash",
			bpf_map_attr{
				.type = (int)bpftime::bpf_map_type::
					BPF_MAP_TYPE_LRU_HASH,
				.key_size = sizeof(uint32_t),
				.value_size = sizeof(uint64_t),
				.max_ents = 2,
				.flags = 0 }) >= 0);
	constexpr int queue_fd = 1412;
	REQUIRE(bpftime_maps_create(
			queue_fd, "helper_host_errno_queue",
			bpf_map_attr{
				.type = (int)bpftime::bpf_map_type::
					BPF_MAP_TYPE_QUEUE,
				.key_size = 0,
				.value_size = sizeof(uint64_t),
				.max_ents = 4,
				.flags = 0 }) >= 0);

	// Same MPK write window bpftime_prog_exec holds around helpers.
	std::optional<shm_write_window_guard> shm_window(std::in_place);

	uint32_t absent_key = 3;
	uint64_t value = 0;
	const uint64_t key_arg = (uint64_t)(uintptr_t)&absent_key;
	const uint64_t value_arg = (uint64_t)(uintptr_t)&value;
	constexpr int sentinel = EDOM;

	// A lookup miss is the hot case: backends set ENOENT, the program only
	// sees a null return.
	errno = sentinel;
	REQUIRE(bpftime_map_lookup_elem_helper(lru_errno_fd, key_arg, 0, 0, 0) == 0);
	REQUIRE(errno == sentinel);

	// Mutation helpers report their error in the return value too.
	errno = sentinel;
	REQUIRE(as_signed(bpftime_map_update_elem_helper(
			lru_errno_fd, key_arg, value_arg, BPF_EXIST, 0)) == -ENOENT);
	REQUIRE(errno == sentinel);
	errno = sentinel;
	REQUIRE(as_signed(bpftime_map_delete_elem_helper(
			lru_errno_fd, key_arg, 0, 0, 0)) == -ENOENT);
	REQUIRE(errno == sentinel);

	// Queue push/pop/peek set ENOENT/E2BIG on the empty and full cases.
	errno = sentinel;
	REQUIRE(as_signed(bpftime_map_pop_elem_helper(queue_fd, value_arg, 0,
						      0, 0)) == -ENOENT);
	REQUIRE(errno == sentinel);
	errno = sentinel;
	REQUIRE(as_signed(bpftime_map_peek_elem_helper(queue_fd, value_arg, 0,
						       0, 0)) == -ENOENT);
	REQUIRE(errno == sentinel);

	// A successful helper also leaves it alone.
	errno = sentinel;
	REQUIRE(bpftime_map_push_elem_helper(queue_fd, value_arg, 0, 0, 0) == 0);
	REQUIRE(errno == sentinel);

	// Internal shm/map lookups never mutate errno; the outermost
	// syscall-server boundary converts nullptr/err_out to ENOENT.
	errno = sentinel;
	REQUIRE(bpftime_map_lookup_elem_with_origin(lru_errno_fd, &absent_key,
						     true) == nullptr);
	REQUIRE(errno == sentinel);

	shm_window.reset();
	bpftime_destroy_global_shm();
}
TEST_CASE("map helpers reject a map argument above INT_MAX",
	  "[map_helpers]")
{
	::shm_remove remover("_MAP_HELPER_ERRNO_SHM");
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	constexpr int array_fd = 1404;
	REQUIRE(bpftime_maps_create(
			array_fd, "helper_map_arg_range",
			bpf_map_attr{ .type = (int)bpftime::bpf_map_type::
					      BPF_MAP_TYPE_ARRAY,
				      .key_size = sizeof(uint32_t),
				      .value_size = sizeof(uint64_t),
				      .max_ents = 1,
				      .flags = 0 }) >= 0);
	uint32_t key = 0;
	uint64_t value = 0x1122334455667788ULL;
	const uint64_t key_arg = (uint64_t)(uintptr_t)&key;
	const uint64_t value_arg = (uint64_t)(uintptr_t)&value;
	REQUIRE(bpftime_map_update_elem_helper(array_fd, key_arg, value_arg,
					       BPF_ANY, 0) == 0);
	REQUIRE(bpftime_map_lookup_elem_helper(array_fd, key_arg, 0, 0, 0) !=
		0);

	// (int) would truncate these to array_fd; the kernel verifier never
	// lets such a scalar reach a map helper.
	for (uint64_t bogus : { (1ULL << 32) | (uint64_t)array_fd,
				(0xffffffffULL << 32) | (uint64_t)array_fd }) {
		REQUIRE(bpftime_map_lookup_elem_helper(bogus, key_arg, 0, 0,
						       0) == 0);
		REQUIRE(as_signed(bpftime_map_update_elem_helper(
				bogus, key_arg, value_arg, BPF_ANY, 0)) < 0);
		REQUIRE(as_signed(bpftime_map_delete_elem_helper(
				bogus, key_arg, 0, 0, 0)) < 0);
	}
	auto *stored = (const uint64_t *)bpftime_map_lookup_elem_helper(
		array_fd, key_arg, 0, 0, 0);
	REQUIRE(stored != nullptr);
	REQUIRE(*stored == value);

	bpftime_destroy_global_shm();
}

TEST_CASE("bpf_map_lookup_percpu_elem (195) reads the value of one CPU",
	  "[map_helpers]")
{
	::shm_remove remover("_MAP_HELPER_ERRNO_SHM");
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	auto ids = bpftime_helper_group::get_shm_maps_helper_group()
			   .get_helper_ids();
	REQUIRE(std::count(ids.begin(), ids.end(), 195) == 1);

	const uint32_t ncpu = (uint32_t)bpftime_possible_cpus();
	std::vector<uint64_t> per_cpu(ncpu);
	for (uint32_t cpu = 0; cpu < ncpu; cpu++)
		per_cpu[cpu] = 0x1000 + cpu;
	uint32_t key = 0, absent_key = 3;
	const uint64_t key_arg = (uint64_t)(uintptr_t)&key;
	int fd = 1405;
	for (auto type : { bpftime::bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY,
			   bpftime::bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH,
			   bpftime::bpf_map_type::BPF_MAP_TYPE_LRU_PERCPU_HASH,
			   bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY }) {
		const bool percpu =
			type != bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY;
		REQUIRE(bpftime_maps_create(
				++fd, "helper_percpu_lookup",
				bpf_map_attr{ .type = (int)type,
					      .key_size = sizeof(uint32_t),
					      .value_size = sizeof(uint64_t),
					      .max_ents = 2,
					      .flags = 0 }) >= 0);
		REQUIRE(bpftime_map_update_elem(fd, &key, per_cpu.data(),
						BPF_ANY) == 0);
		errno = E2BIG;
		for (uint32_t cpu = 0; cpu < ncpu; cpu++) {
			auto *v = (const uint64_t *)
				bpftime_map_lookup_percpu_elem_helper(
					fd, key_arg, cpu, 0, 0);
			REQUIRE((v != nullptr) == percpu);
			if (v != nullptr)
				REQUIRE(*v == per_cpu[cpu]);
		}
		// Like the kernel: NULL for a CPU out of range or a missing key.
		REQUIRE(bpftime_map_lookup_percpu_elem_helper(fd, key_arg, ncpu,
							      0, 0) == 0);
		REQUIRE(bpftime_map_lookup_percpu_elem_helper(
				fd, (uint64_t)(uintptr_t)&absent_key, 0, 0,
				0) == 0);
		REQUIRE(errno == E2BIG);
	}

	bpftime_destroy_global_shm();
}
#endif
