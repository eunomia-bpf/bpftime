#include <ebpf-vm.h>
/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "unit-test/common_def.hpp"
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <sys/wait.h>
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
	test_global_shm fixture("bpftime_handler_bounds_test_shm");
    REQUIRE(bpftime_kprobe_create(0,"test",0,false,0)==0);
    int n=bpftime_capacity();
    for(int fd:{n,n+1}){
        REQUIRE(bpftime_kprobe_create(fd,"test",0,false,0)==-ENOSPC);
        REQUIRE(!bpftime_handler(fd,0));
    }
    REQUIRE(!bpftime_handler(-1,0));
    REQUIRE(bpftime_handler(0,4));
}

TEST_CASE("standalone handle allocation stops at the handler table bound")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	env_var_guard max_fd_guard("BPFTIME_MAX_FD_COUNT");
	const char *seg_name = "bpftime_slot_allocation_bounds_test_shm";
	shm_name_guard.set(seg_name);
	max_fd_guard.set(std::to_string(TEST_FD_COUNT));

	shm_remove remove_guard{ seg_name };
	test_global_shm fixture(seg_name);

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
		int fd = bpftime_maps_create(-1, "bounds_map", attr);
		REQUIRE(fd == expected--);
	}
	REQUIRE(expected == 2);

	// Full pool: -ENOSPC, never an index outside the table.
	int overflow_fd = bpftime_maps_create(-1, "bounds_overflow", attr);
	REQUIRE(overflow_fd == -ENOSPC);

	// An explicit out-of-range fd is still rejected by the manager.
	REQUIRE(bpftime_maps_create(static_cast<int>(TEST_FD_COUNT),
				"bounds_explicit", attr) == -ENOSPC);
}

TEST_CASE("clear_all releases an installed but unpublished RESERVED slot")
{
	uint32_t slots[TEST_FD_COUNT]{};
	constexpr int fd = 3;
	auto reserve = [&] {
		auto ticket = bpftime_rs_handler_table_prepare(
			slots, TEST_FD_COUNT, fd, false);
		REQUIRE(ticket != 0);
		REQUIRE(bpftime_rs_handler_table_finish(
			slots, TEST_FD_COUNT, fd, ticket, true));
		REQUIRE(bpftime_rs_handler_table_installed(slots, TEST_FD_COUNT, fd));
		return ticket;
	};
	const auto old = reserve();
	REQUIRE_FALSE(bpftime_rs_handler_table_is_free(slots,TEST_FD_COUNT,fd));
	REQUIRE_FALSE(bpftime_rs_handler_table_is_allocated(slots,TEST_FD_COUNT,fd));
	REQUIRE(bpftime_rs_handler_table_claim_reset(slots,TEST_FD_COUNT,fd));bpftime_rs_handler_table_clear(slots,TEST_FD_COUNT,fd);
	REQUIRE(bpftime_rs_handler_table_is_free(slots,TEST_FD_COUNT,fd));
	

	const auto next = reserve();
	CHECK_FALSE(bpftime_rs_handler_table_publish(slots, TEST_FD_COUNT, fd, old));
	REQUIRE(bpftime_rs_handler_table_publish(slots, TEST_FD_COUNT, fd, next));
	REQUIRE(bpftime_rs_handler_table_claim_reset(slots,TEST_FD_COUNT,fd));bpftime_rs_handler_table_clear(slots,TEST_FD_COUNT,fd);
}

TEST_CASE("allocation skips abandoned reservations until server reset")
{
	test_global_shm session("bpftime_reserved_slot");
	
	const int high = bpftime_reserve_fd();
	REQUIRE(high > 4);
	runtime_config config;
	config.allow_non_buildin_map_types = true;
	bpftime_set_runtime_config(std::move(config));
	const bpf_map_attr attr{ .type = int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
				 .key_size = 4,
				 .value_size = 4,
				 .max_ents = 1 };
	REQUIRE(bpftime_maps_create(5, "source", attr) == 5);
	for (int fd : { 3, high }) {
		const auto pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			// Exit inside map_init, after reservation but before
			// publish.
			bpftime_map_ops ops{};
			ops.alloc_map = [](int, const char *,
					   bpf_map_attr) -> int { _exit(0); };
			bpftime_register_map_ops(2000, &ops);
			bpftime_maps_create(fd, "abandoned", { .type = 2000 });
			_exit(1);
		}
		int status;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		CHECK_FALSE(bpftime_handler(fd,0));
		CHECK(bpftime_maps_create(fd, "collision", attr) == -EEXIST);
		CHECK(bpftime_maps_dup(5, fd) == -EEXIST);
		CHECK(bpftime_map_refs(5) == 1);
		bpftime_close(fd);
		CHECK_FALSE(bpftime_handler(fd,0));
		CHECK(bpftime_maps_create(fd,"still_reserved",attr)==-EEXIST);
	}
	CHECK(bpftime_reserve_fd() == high - 1);
	bpftime_fd_hooks([](int floor){return floor;},[](int){},nullptr);
    int next=bpftime_reserve_fd();
    bpftime_fd_hooks(nullptr,nullptr,nullptr);
    CHECK(next == 4);

	REQUIRE(bpftime_kprobe_create(4, "live", 0, false, 0) == 4);
	bpftime_epoch(true);
	CHECK(bpftime_reserve_fd() == high);
	for (int fd : { 3, 4, high })
		CHECK(bpftime_kprobe_create(fd, "reused", 0, false, 0) == fd);
}

TEST_CASE("reset during map initialization preserves the replacement")
{
	test_global_shm session("bpftime_reset_during_init");
	runtime_config config;
	config.allow_non_buildin_map_types = true;
	bpftime_set_runtime_config(std::move(config));
	
	bpftime_map_ops ops{};
	ops.alloc_map = [](int fd, const char *, bpf_map_attr) {
		
		bpftime_epoch(true);
		return bpftime_kprobe_create(fd, "replacement", 0, false, 0) == fd ?
			       0 : -EINVAL;
	};
	REQUIRE(bpftime_register_map_ops(2000, &ops) == 0);
	const int rc = bpftime_maps_create(3, "cancelled", { .type = 2000 });
	ops = {};
	bpftime_register_map_ops(2000, &ops);
	CHECK(rc == -EBUSY);
	REQUIRE(bpftime_handler(3,0));
	CHECK(bpftime_handler(3,4) != nullptr);
}

TEST_CASE("handler name limits and long-name spill pool")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	const char *seg_name = "bpftime_name_length_test_shm";
	shm_name_guard.set(seg_name);
	shm_remove remove_guard{ seg_name };
	test_global_shm fixture(seg_name);
	

	// Hard limits reject and leave no partial handler behind.
	REQUIRE(bpftime_maps_create(10,
				std::string(sizeof(Handler::name), 'm')
					.c_str(),
				bpf_map_attr{}) == -ENAMETOOLONG);
	errno = EDOM;
	REQUIRE(bpftime_progs_create(10, nullptr, 1, "invalid", 0) == -EINVAL);
	ebpf_inst word{};
	REQUIRE(bpftime_progs_create(10, &word, 0, "empty", 0) == -EINVAL);
	REQUIRE(bpftime_progs_create(10, &word, SIZE_MAX, "overflow", 0) ==
		-EINVAL);
	auto *wrapped = reinterpret_cast<const ebpf_inst *>(UINTPTR_MAX - 7);
	REQUIRE(bpftime_progs_create(10, wrapped, 1, "wrapped", 0) == -EINVAL);
	REQUIRE(bpftime_uprobe_create(11, getpid(), "libc.so.6", UINT64_MAX, false,
			       0) == -EINVAL);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_uprobe_create(11, getpid(),
			       std::string(2048, 'x').c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	REQUIRE(!bpftime_handler(10,0));REQUIRE(!bpftime_handler(11,0));
	// The 1456-byte mangled CUTLASS kernel symbol spills and reads back.
	const std::string long_func(1456, 'k');
	REQUIRE(bpftime_kprobe_create(12, long_func.c_str(), 0, false, 0) == 12);
	REQUIRE(bpftime_handler(12,4)->spill>=0);REQUIRE(std::string(bpftime_handler_name(12))==long_func);

	// Beyond the pool cell is rejected; closing the handler reuses the slot.
	REQUIRE(bpftime_kprobe_create(14,
			       std::string(2048, 'h')
				       .c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	bpftime_close(12);
	REQUIRE(bpftime_kprobe_create(12, long_func.c_str(), 0, false, 0) == 12);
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
	errno = EDOM;
	REQUIRE(bpftime_link_create(6, &link) == -EBADF);
	CHECK(errno == EDOM);
	REQUIRE(bpftime_tracepoint_create(7, 0, 1) == 7);
	link.target_fd = 7;
	REQUIRE(bpftime_link_create(6, &link) == 6);
	bpftime_close(5);
	CHECK_FALSE(bpftime_is_map_referenced_by_prog(3));
	CHECK_FALSE(bpftime_handler(6,0));
}
