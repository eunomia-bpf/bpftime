/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "unit-test/common_def.hpp"
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm_internal.hpp"
#include "handler/link_handler.hpp"
#include "handler/handler_manager.hpp"
#include <variant>
#include <string>
#include <vector>
using namespace bpftime;

namespace
{
constexpr size_t TEST_FD_COUNT = 128;

} // namespace

TEST_CASE("handler_manager rejects out-of-range fds without corrupting shm")
{
	test_managed_shm fixture("bpftime_handler_bounds_test_shm", 1 << 20);
	auto &segment = fixture.shm;
	handler_manager manager(segment, TEST_FD_COUNT);

	REQUIRE(manager.set_handler(0, bpf_link_handler(0, 0), segment) == 0);

	// Out-of-range writes must fail instead of writing past the pool
	REQUIRE(manager.set_handler(static_cast<int>(TEST_FD_COUNT),
				    bpf_link_handler(0, 0), segment) ==
		-ENOSPC);
	REQUIRE(manager.set_handler(static_cast<int>(TEST_FD_COUNT) + 1,
				    bpf_link_handler(0, 0), segment) ==
		-ENOSPC);
	REQUIRE(manager.set_handler(-1, bpf_link_handler(0, 0), segment) ==
		-ENOSPC);

	// The in-range slot must still hold the original handler
	REQUIRE(std::holds_alternative<bpf_link_handler>(
		manager.get_handler(0)));

	// Out-of-range reads must return the unused sentinel, not read past
	// the end of the pool
	REQUIRE(std::holds_alternative<unused_handler>(
		manager.get_handler(static_cast<int>(TEST_FD_COUNT))));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager.get_handler(-1)));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager[static_cast<int>(TEST_FD_COUNT)]));
	REQUIRE(std::holds_alternative<unused_handler>(manager[-1]));
}

TEST_CASE("standalone handle allocation stops at the handler table bound")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	env_var_guard max_fd_guard("BPFTIME_MAX_FD_COUNT");
	const char *seg_name = "bpftime_slot_allocation_bounds_test_shm";
	shm_name_guard.set(seg_name);
	max_fd_guard.set(std::to_string(TEST_FD_COUNT));

	shm_remove remove_guard{ seg_name };
	bpftime_shm shm(seg_name, shm_open_type::SHM_REMOVE_AND_CREATE);

	// Filling the pool with slots must not open any OS descriptors.
	bpf_map_attr attr {
		.type = static_cast<int>(bpf_map_type::BPF_MAP_TYPE_ARRAY),
		.key_size = sizeof(uint32_t),
		.value_size = sizeof(uint32_t),
		.max_ents = 1
	};
	int expected = static_cast<int>(TEST_FD_COUNT) - 1;
	for (int allocated = 3; allocated < static_cast<int>(TEST_FD_COUNT);
	     ++allocated) {
		int fd = shm.add_bpf_map(-1, "bounds_map", attr);
		REQUIRE(fd == expected--);
	}
	REQUIRE(expected == 2);

	// Full pool: -ENOSPC, never an index outside the table.
	int overflow_fd = shm.add_bpf_map(-1, "bounds_overflow", attr);
	REQUIRE(overflow_fd == -ENOSPC);

	// An explicit out-of-range fd is still rejected by the manager.
	REQUIRE(shm.add_bpf_map(static_cast<int>(TEST_FD_COUNT),
				"bounds_explicit", attr) == -ENOSPC);
}

TEST_CASE("handler name limits and long-name spill pool")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	const char *seg_name = "bpftime_name_length_test_shm";
	shm_name_guard.set(seg_name);
	shm_remove remove_guard{ seg_name };
	bpftime_shm shm(seg_name, shm_open_type::SHM_REMOVE_AND_CREATE);
	auto *manager = shm.get_manager();

	// Hard inline limits reject and leave no partial handler behind.
	REQUIRE(shm.add_bpf_map(10,
				std::string(BPFTIME_HANDLER_NAME_LEN, 'm')
					.c_str(),
				bpf_map_attr{}) == -ENAMETOOLONG);
	errno = EDOM;
	REQUIRE(shm.add_bpf_prog(10, nullptr, 1, "invalid", 0) == -EINVAL);
	ebpf_inst word{};
	REQUIRE(shm.add_bpf_prog(10, &word, 0, "empty", 0) == -EINVAL);
	REQUIRE(shm.add_bpf_prog(10, &word, SIZE_MAX, "overflow", 0) ==
		-EINVAL);
	auto *wrapped = reinterpret_cast<const ebpf_inst *>(UINTPTR_MAX - 7);
	REQUIRE(shm.add_bpf_prog(10, wrapped, 1, "wrapped", 0) == -EINVAL);
	REQUIRE(shm.add_uprobe(11, getpid(), "libc.so.6", UINT64_MAX, false,
			       0) == -EINVAL);
	REQUIRE(errno == EDOM);
	REQUIRE(shm.add_uprobe(11, getpid(),
			       std::string(BPFTIME_MODULE_NAME_LEN, 'x')
				       .c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	REQUIRE(std::holds_alternative<unused_handler>(
		manager->get_handler(10)));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager->get_handler(11)));

	// The 1456-byte mangled CUTLASS kernel symbol spills and reads back.
	const std::string long_func(1456, 'k');
	REQUIRE(shm.add_kprobe(12, long_func.c_str(), 0, false, 0) == 12);
	const auto &kp = std::get<kprobe_perf_event_data>(
		std::get<bpf_perf_event_handler>(manager->get_handler(12))
			.data);
	REQUIRE(kp.long_name_idx >= 0);
	REQUIRE(std::string(manager->get_long_name(kp.long_name_idx)) ==
		long_func);

	// Beyond the pool cell is rejected; closing the handler reuses the slot.
	REQUIRE(shm.add_kprobe(14,
			       std::string(BPFTIME_LONG_NAME_LEN, 'h')
				       .c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	shm.close_fd(12);
	REQUIRE(shm.add_kprobe(12, long_func.c_str(), 0, false, 0) == 12);
}

TEST_CASE("SHM links validate perf targets and retain only LDDW map references")
{
	test_global_shm session("bpftime_link_map_refs");
	bpf_map_attr array{ .type = int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
			    .key_size = 4,
			    .value_size = 4,
			    .max_ents = 1 };
	REQUIRE(bpftime_maps_create(3, "data", array) == 3);
	REQUIRE(bpftime_maps_create(4, "payload", array) == 4);
	// The second word of LDDW is never a separate map reference.
	ebpf_inst words[] = { { 0x18, 0, 2, 0, 3 }, { 0x18, 0, 1, 0, 4 } };
	REQUIRE(bpftime_progs_create(5, words, 2, "reader", 2) == 5);
	CHECK(bpftime_is_map_referenced_by_prog(3));
	CHECK_FALSE(bpftime_is_map_referenced_by_prog(4));

	bpf_link_create_args link{};
	link.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	link.prog_fd = 5;
	link.target_fd = 4;
	REQUIRE(bpftime_link_create(6, &link) == -1);
	CHECK(errno == EBADF);
	REQUIRE(bpftime_tracepoint_create(7, 0, 1) == 7);
	link.target_fd = 7;
	REQUIRE(bpftime_link_create(6, &link) == 6);
	bpftime_close(5);
	CHECK_FALSE(bpftime_is_map_referenced_by_prog(3));
	CHECK_FALSE(shm_holder.global_shared_memory.is_exist_fake_fd(6));
}
