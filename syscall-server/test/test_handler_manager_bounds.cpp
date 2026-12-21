#include <ebpf-vm.h>
/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm.h"
#include <linux/bpf.h>
#include "common_def.hpp"
#include "catch2/catch_test_macros.hpp"

#include <sys/wait.h>
#include <string>
using namespace bpftime;

TEST_CASE("allocation skips abandoned reservations until server reset")
{
	test_global_shm session("bpftime_reserved_slot");

	const int high = bpftime_reserve_fd();
	REQUIRE(high > 4);
	bpftime_config()->allow_non_buildin_map_types = true;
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

TEST_CASE("handler name limits and long-name spill pool")
{
	test_global_shm fixture("bpftime_name_length_test_shm");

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

TEST_CASE("External map callbacks preserve keys and values across the C ABI")
{
	test_global_shm fixture("external_map");
	bpftime_config()->allow_non_buildin_map_types = true;
	static uint64_t values[100];
	bpftime_map_ops ops{
		.elem_lookup = [](int, const void *k, bool) -> void * {
			return &values[*static_cast<const uint32_t *>(k)];
		},
		.elem_update = [](int, const void *k, const void *v, uint64_t, bool) -> long {
			values[*static_cast<const uint32_t *>(k)] = *static_cast<const uint64_t *>(v);
			return 0;
		},
	};
	REQUIRE(bpftime_register_map_ops(2000, &ops) == 0);
	REQUIRE(bpftime_maps_create(7, "external", { .type = 2000, .key_size = 4,
			.value_size = 8, .max_ents = 100 }) == 7);
	for (uint32_t k = 0; k < 100; ++k) {
		uint64_t v = UINT64_MAX - k;
		REQUIRE(bpftime_map_update_elem_with_origin(7, &k, &v, 0, false) == 0);
	}
	for (uint32_t k = 0; k < 100; ++k) {
		auto *v = bpftime_map_lookup_elem_with_origin(7, &k, false);
		REQUIRE(v);
		CHECK(*static_cast<const uint64_t *>(v) == UINT64_MAX - k);
	}
	bpftime_close(7);
	ops = {};
	REQUIRE(bpftime_register_map_ops(2000, &ops) == 0);
}
