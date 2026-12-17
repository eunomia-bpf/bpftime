/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * Kernel `array_map_get_next_key` contract for the two sparse array
 * backends (prog array, perf-event array): the walk is dense over the
 * index range, an absent or out-of-range key restarts at index 0, and only
 * the last index reports -ENOENT. Reported in #782.
 */
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm.hpp"
#include "../common_def.hpp"
#include <cerrno>
#include <cstdint>
#include <unistd.h>
#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cstring>
#include <memory>
#include <string>
#if __linux__
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <unistd.h>
#endif

#if __linux__
#include <linux/bpf.h>
#include <linux/filter.h>

using namespace bpftime;

namespace
{
constexpr int prog_array_fd = 1201;
constexpr int perf_array_fd = 1202;
constexpr int target_prog_fd = 1203;

void create_map_or_skip(int fd, const char *name, int type, uint32_t max_ents)
{
	REQUIRE(bpftime_maps_create(fd, name,
				    bpf_map_attr{ .type = type,
						  .key_size = 4,
						  .value_size = 4,
						  .max_ents = max_ents }) >= 0);
}

// The three transitions the kernel defines, for one backend.
void check_array_iteration(int fd)
{
	uint32_t next = 0xffffffffu;
	errno = 0;

	// A null key starts at the first index; -ENOENT must not leak.
	REQUIRE(bpftime_map_get_next_key(fd, nullptr, &next) == 0);
	REQUIRE(next == 0);

	// An in-range key advances by one.
	const uint32_t first = 0;
	REQUIRE(bpftime_map_get_next_key(fd, &first, &next) == 0);
	REQUIRE(next == 1);

	// An out-of-range key restarts at 0 rather than reporting -EINVAL.
	const uint32_t past_end = 99;
	next = 0xffffffffu;
	errno = 0;
	REQUIRE(bpftime_map_get_next_key(fd, &past_end, &next) == 0);
	REQUIRE(next == 0);
	REQUIRE(errno == 0);

	// The last index is the only one that ends the walk.
	const uint32_t last = 3;
	next = 0xffffffffu;
	errno = EDOM;
	REQUIRE(bpftime_map_get_next_key(fd, &last, &next) == -ENOENT);
	REQUIRE(errno == EDOM);
}
} // namespace

TEST_CASE("prog array get_next_key follows kernel array semantics",
	  "[prog_array][map_iteration]")
{
	const test_shm_name shm_name("BPFTIME_PROG_ARRAY_ITER_TEST_SHM");
	shm_remove remover(shm_name);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);

	create_map_or_skip(prog_array_fd, "prog_array_iter",
			   BPF_MAP_TYPE_PROG_ARRAY, 4);
	create_map_or_skip(perf_array_fd, "perf_array_iter",
			   BPF_MAP_TYPE_PERF_EVENT_ARRAY, 4);

	SECTION("prog array")
	{
		// A sparse array: only slot 0 is populated. The walk still
		// visits 1..3, because array iteration does not skip holes.
		struct bpf_insn insn[] = {
			BPF_MOV64_IMM(0, 0),
			BPF_EXIT_INSN(),
		};
		REQUIRE(bpftime_progs_create(
				target_prog_fd, (const ebpf_inst *)insn,
				sizeof(insn) / sizeof(insn[0]), "iter_target",
				(int)BPF_PROG_TYPE_SOCKET_FILTER) >= 0);
		const uint32_t key0 = 0;
		REQUIRE(bpftime_map_update_elem(prog_array_fd, &key0,
						 &target_prog_fd, 0) == 0);
		check_array_iteration(prog_array_fd);
	}

	SECTION("perf event array")
	{
		check_array_iteration(perf_array_fd);
	}

	SECTION("invalid key or value size is rejected")
	{
		for (int type : { (int)BPF_MAP_TYPE_PROG_ARRAY,
				  (int)BPF_MAP_TYPE_PERF_EVENT_ARRAY }) {
			CAPTURE(type);
			REQUIRE(bpftime_maps_create(
					-1, "bad_key",
					bpf_map_attr{ .type = type,
						      .key_size = 8,
						      .value_size = 4,
						      .max_ents = 4 }) < 0);
			REQUIRE(bpftime_maps_create(
					-1, "bad_value",
					bpf_map_attr{ .type = type,
						      .key_size = 4,
						      .value_size = 8,
						      .max_ents = 4 }) < 0);
		}
	}
}

#endif

TEST_CASE("kernel mmapable array map element stride rounds up to eight bytes")
{
	REQUIRE(bpftime::kernel_array_map_elem_stride(1) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(4) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(7) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(8) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(9) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(12) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(16) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(20) == 24);
}

#if __linux__
// Real failure mode: a privileged BPF_F_MMAPABLE array map with four-byte
// values, driven through the production mmap accessors. On master the
// key * value_size addressing makes every key >= 1 read or write the wrong
// slot, so the round-trip assertions below fail there.
TEST_CASE("kernel mmapable array map round-trips four-byte values by stride")
{
	constexpr uint32_t value_size = sizeof(uint32_t);
	constexpr uint32_t num_entries = 8;
	// Pid suffix rules out cross-run/cross-build EEXIST: every process gets
	// a unique segment name, so create_only can only fail on a genuine
	// environment error (EACCES/ENOSPC), never on a stale leftover.
	const std::string shm_name =
		"_KERNEL_ARRAY_STRIDE_REAL_MAP_TEST-" +
		std::to_string(getpid());

	LIBBPF_OPTS(bpf_map_create_opts, create_opts);
	create_opts.map_flags = BPF_F_MMAPABLE;
	int map_fd = bpf_map_create(BPF_MAP_TYPE_ARRAY, "stride_array",
				    sizeof(uint32_t), value_size,
				    num_entries, &create_opts);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable in sandbox "
		     "(errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);

	struct bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(map_fd, &info, &info_len) == 0);
	REQUIRE(info.type == BPF_MAP_TYPE_ARRAY);
	REQUIRE(info.value_size == value_size);
	REQUIRE(info.max_entries == num_entries);

	// Only the segment creation is allowed to skip, and only for real
	// resource errors. Everything below is production behavior and must
	// fail the test rather than be hidden by a skip.
	std::unique_ptr<boost::interprocess::managed_shared_memory> mem_holder;
	try {
		// Brace initialization is required: parentheses here parse as
		// a function declaration (most vexing parse), which would
		// create no remover and leak the 20 MiB segment every run.
		shm_remove remover{ std::string(shm_name) };
		mem_holder =
			std::make_unique<boost::interprocess::managed_shared_memory>(
				boost::interprocess::create_only,
				shm_name.c_str(), 20 << 20);
	} catch (const boost::interprocess::interprocess_exception &e) {
		const int ec = e.get_native_error();
		if (ec == EACCES || ec == ENOSPC)
			SKIP("sandbox rejects shared-memory creation: "
			     << e.what());
		throw; // any other error (e.g. EEXIST bug) must fail
	}
	auto &mem = *mem_holder;

	// km_id > 0 selects the kernel-backed, mmap'ed implementation.
	// Scope the map inside its own block so its destructor (and any
	// segment-manager-backed members it owns) runs to completion before
	// the shared-memory segment below is deleted. Destroying the segment
	// first would let a later destructor touch unmapped memory.
	{
		bpftime::array_map_kernel_user_impl map(
			mem, info.id, value_size, num_entries);

		// Direction 1: kernel writes each key, the mmap accessor must
		// read back the value belonging to that key (master fails for
		// key >= 1).
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0x9E3779B1u * (k + 1u);
			REQUIRE(bpf_map_update_elem(map_fd, &k, &value,
						    BPF_ANY) == 0);
		}
		for (uint32_t k = 0; k < num_entries; ++k) {
			void *ptr = map.elem_lookup(&k);
			REQUIRE(ptr != nullptr);
			REQUIRE(*static_cast<uint32_t *>(ptr) ==
				0x9E3779B1u * (k + 1u));
		}

		// Direction 2: the mmap accessor writes by stride, the kernel
		// must observe each key independently (master corrupts
		// neighbouring slots for key >= 1).
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0x85EBCA77u ^ (k * 0x01010101u);
			REQUIRE(map.elem_update(&k, &value, BPF_ANY) == 0);
		}
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0;
			REQUIRE(bpf_map_lookup_elem(map_fd, &k, &value) == 0);
			REQUIRE(value ==
				(0x85EBCA77u ^ (k * 0x01010101u)));
		}

		// Direction 3: the mmap delete path zeroes the targeted slot
		// only.
		uint32_t target = num_entries / 2;
		REQUIRE(map.elem_delete(&target) == 0);
		uint32_t zeroed = 0xFFFFFFFFu;
		REQUIRE(bpf_map_lookup_elem(map_fd, &target, &zeroed) == 0);
		REQUIRE(zeroed == 0);
		uint32_t neighbour = 0;
		uint32_t neighbour_key = target + 1;
		REQUIRE(bpf_map_lookup_elem(map_fd, &neighbour_key,
					   &neighbour) == 0);
		REQUIRE(neighbour ==
			(0x85EBCA77u ^
			 (neighbour_key * 0x01010101u)));
	} // map destructor runs here, before the segment is deleted.

	// mem_holder destructor runs here, after the map's inner block;
	// the remover's destructor then unlinks the segment name.
	close(map_fd);
}
#endif
