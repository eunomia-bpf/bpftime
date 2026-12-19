// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026, eunomia-bpf org
// All rights reserved.
//
// BPF_F_RDONLY / BPF_F_WRONLY are enforced centrally in bpf_map_handler for
// syscall-origin calls (from_syscall=true) while BPF helper-origin calls
// (from_syscall=false) keep full access. Syscall-side semantics across map
// types are gated by upstream Linux test_maps (test_map_rdonly/test_map_wronly);
// this test pins the bpftime-specific helper-vs-syscall origin split.
#include "catch2/catch_test_macros.hpp"
#include "linux/bpf.h"
#include "bpftime_handler.hpp"
#include "unit-test/common_def.hpp"
#include "bpftime_shm.hpp"
#include <cerrno>
#include <cstdint>
#include <string>
#include <unistd.h>
#include <variant>

using namespace boost::interprocess;
using namespace bpftime;

TEST_CASE("bpf_map_handler separates helper and syscall origin for RDONLY/WRONLY",
	  "[map_flags]")
{
	const std::string shm_name =
		"_MAP_FLAGS_ORIGIN_TEST_" + std::to_string(getpid());
	::shm_remove remover(shm_name.c_str());
	managed_shared_memory segment(create_only, shm_name.c_str(), 4 << 20);
	auto *manager = segment.construct<handler_manager>(
		"_flags_origin_manager")(segment, MIN_MAX_FD_COUNT);

	auto make = [&](int fd, bpftime::bpf_map_type t, uint32_t ksz,
			uint64_t flags) -> const bpf_map_handler & {
		REQUIRE(manager->set_handler(
				fd,
				bpf_map_handler(fd, (int)t, ksz, sizeof(uint64_t),
						8, flags, "flag_map", segment),
				segment) == fd);
		return std::get<bpf_map_handler>((*manager)[fd]);
	};

	uint32_t k = 1, nk = 0;
	uint64_t v = 0x1234, out = 0;
	const auto &h_ro = make(1, bpftime::bpf_map_type::BPF_MAP_TYPE_HASH, 4,
				BPF_F_RDONLY);
	const auto &h_wo = make(2, bpftime::bpf_map_type::BPF_MAP_TYPE_HASH, 4,
				BPF_F_WRONLY);
	const auto &q_ro = make(3, bpftime::bpf_map_type::BPF_MAP_TYPE_QUEUE, 0,
				BPF_F_RDONLY);
	const auto &q_wo = make(4, bpftime::bpf_map_type::BPF_MAP_TYPE_QUEUE, 0,
				BPF_F_WRONLY);

	// Keyed RDONLY/WRONLY: helper keeps full R/W; syscall gets EPERM on denied side.
	REQUIRE(h_ro.map_update_elem(&k, &v, BPF_ANY, false) == 0);
	REQUIRE(h_ro.map_lookup_elem(&k, true) != nullptr);
	errno = EDOM;
	REQUIRE(h_ro.map_update_elem(&k, &v, BPF_ANY, true) == -EPERM);
	REQUIRE(h_ro.map_delete_elem(&k, true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(h_ro.map_delete_elem(&k, false) == 0);

	REQUIRE(h_wo.map_update_elem(&k, &v, BPF_ANY, true) == 0);
	REQUIRE(h_wo.map_lookup_elem(&k, false) != nullptr);
	int err = 0;
	errno = EDOM;
	REQUIRE(h_wo.map_lookup_elem(&k, true, &err) == nullptr);
	REQUIRE(err == -EPERM);
	REQUIRE(h_wo.bpf_map_get_next_key(nullptr, &nk, true) == -EPERM);
	REQUIRE(errno == EDOM);

	// Keyless RDONLY/WRONLY: same origin split on push/peek/pop.
	REQUIRE(q_ro.map_push_elem(&v, BPF_ANY, false) == 0);
	errno = EDOM;
	REQUIRE(q_ro.map_push_elem(&v, BPF_ANY, true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(q_ro.map_peek_elem(&out, true) == 0);
	REQUIRE(q_ro.map_pop_elem(&out, false) == 0);

	REQUIRE(q_wo.map_push_elem(&v, BPF_ANY, true) == 0);
	errno = EDOM;
	REQUIRE(q_wo.map_peek_elem(&out, true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(q_wo.map_pop_elem(&out, false) == 0);

	manager->clear_all(segment);
	segment.destroy_ptr(manager);
}

#if __linux__
TEST_CASE("map shim separates syscall and BPF-helper access origin",
	  "[map_flags]")
{
	const test_shm_name shm_name("_MAP_FLAGS_SHIM_TEST_SHM");
	::shm_remove remover(shm_name);
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	constexpr int lru_t = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_LRU_HASH;
	REQUIRE(bpftime_maps_create(1201, "lru_ro",
				    { .type = lru_t, .key_size = 4,
				      .value_size = 8, .max_ents = 8,
				      .flags = BPF_F_RDONLY }) >= 0);
	REQUIRE(bpftime_maps_create(1202, "lru_wo",
				    { .type = lru_t, .key_size = 4,
				      .value_size = 8, .max_ents = 8,
				      .flags = BPF_F_WRONLY }) >= 0);

	uint32_t key = 7;
	uint64_t val = 0x11223344ULL;
	REQUIRE(bpftime_map_update_elem_with_origin(1201, &key, &val, BPF_ANY, false) == 0);
	REQUIRE(bpftime_map_lookup_elem(1201, &key) != nullptr);
	errno = EDOM;
	REQUIRE(bpftime_map_update_elem(1201, &key, &val, BPF_ANY) == -EPERM);
	REQUIRE(errno == EDOM);

	REQUIRE(bpftime_map_update_elem(1202, &key, &val, BPF_ANY) == 0);
	REQUIRE(bpftime_map_lookup_elem_with_origin(1202, &key, false) != nullptr);
	errno = EDOM;
	REQUIRE(bpftime_map_lookup_elem(1202, &key) == nullptr);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_map_delete_elem_with_origin(1202, &key, false) == 0);

	bpftime_destroy_global_shm();
}
#endif
