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
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "unit-test/common_def.hpp"
#include "bpftime_shm.hpp"
#include <cerrno>
#include <cstdint>
#include <unistd.h>
#include <variant>

using namespace bpftime;

TEST_CASE("bpf_map_handler separates helper and syscall origin for RDONLY/WRONLY",
	  "[map_flags]")
{
	test_global_shm holder("_MAP_FLAGS_ORIGIN_TEST_");
	auto make=[](int fd,bpftime::bpf_map_type type,uint32_t key,uint64_t flags){
        REQUIRE(bpftime_maps_create(fd,"flag_map",{.type=int(type),.key_size=key,.value_size=8,.max_ents=8,.flags=flags})==fd);
        return fd;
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
	REQUIRE(bpftime_map_update_elem_with_origin(h_ro, &k, &v, BPF_ANY, false) == 0);
	REQUIRE(bpftime_map_lookup_elem_with_origin(h_ro, &k, true) != nullptr);
	errno = EDOM;
	REQUIRE(bpftime_map_update_elem_with_origin(h_ro, &k, &v, BPF_ANY, true) == -EPERM);
	REQUIRE(bpftime_map_delete_elem_with_origin(h_ro, &k, true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_map_delete_elem_with_origin(h_ro, &k, false) == 0);

	REQUIRE(bpftime_map_update_elem_with_origin(h_wo, &k, &v, BPF_ANY, true) == 0);
	REQUIRE(bpftime_map_lookup_elem_with_origin(h_wo, &k, false) != nullptr);
	int err = 0;
	errno = EDOM;
	REQUIRE(bpftime_map_lookup(h_wo,&k,&err) == nullptr);
	REQUIRE(err == -EPERM);
	REQUIRE(bpftime_map_get_next_key(h_wo,nullptr,&nk) == -EPERM);
	REQUIRE(errno == EDOM);

	// Keyless RDONLY/WRONLY: same origin split on push/peek/pop.
	REQUIRE(bpftime_map_apply(q_ro,5,nullptr,&v,BPF_ANY, false) == 0);
	errno = EDOM;
	REQUIRE(bpftime_map_apply(q_ro,5,nullptr,&v,BPF_ANY, true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_map_apply(q_ro,6,nullptr,&out,0,true) == 0);
	REQUIRE(bpftime_map_apply(q_ro,7,nullptr,&out,0,false) == 0);

	REQUIRE(bpftime_map_apply(q_wo,5,nullptr,&v,BPF_ANY, true) == 0);
	errno = EDOM;
	REQUIRE(bpftime_map_apply(q_wo,6,nullptr,&out,0,true) == -EPERM);
	REQUIRE(errno == EDOM);
	REQUIRE(bpftime_map_apply(q_wo,7,nullptr,&out,0,false) == 0);

	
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
