/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.

 */
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm.hpp"
#include "../common_def.hpp"
#include <cerrno>
#include <cstdint>
#include <unistd.h>

#if __linux__
#include <linux/bpf.h>
#include <linux/filter.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <bpf_map/shared/kernel_user_map.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>

using namespace bpftime;

// Real failure mode: a privileged BPF_F_MMAPABLE array with four-byte values
// driven through the production mmap accessors. Bare key * value_size
// addressing misplaces every slot past key 0; the kernel stride fixes it.
TEST_CASE("kernel mmapable array map indexes four-byte values by stride")
{
	constexpr uint32_t n = 8, vs = sizeof(uint32_t);
	LIBBPF_OPTS(bpf_map_create_opts, opts);
	opts.map_flags = BPF_F_MMAPABLE;
	int fd = bpf_map_create(BPF_MAP_TYPE_ARRAY, "stride_array", vs, vs,
				n, &opts);
	if (fd < 0 && (errno == EPERM || errno == EACCES ||
		       errno == ENODEV || errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable");
	REQUIRE(fd >= 0);
	bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(fd, &info, &info_len) == 0);
	test_shm_name shm_name("KArrayStride");
	shm_remove remover{ shm_name };
	boost::interprocess::managed_shared_memory mem(
		boost::interprocess::create_only, shm_name, 20 << 20);
	{
		kernel_user_map_impl map(
			shm_init_ctx(mem), shm_map_slot{ 7 },
			bpftime::bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY, info.id,
			vs, n);
		for (uint32_t k = 0; k < n; ++k) {
			uint32_t w = 0x9E3779B1u * (k + 1);
			REQUIRE(bpf_map_update_elem(fd, &k, &w, BPF_ANY) == 0);
			REQUIRE(*(uint32_t *)map.elem_lookup(&k) == w);
			uint32_t u = 0x85EBCA77u ^ (k * 0x01010101u);
			REQUIRE(map.elem_update(&k, &u, BPF_ANY) == 0);
			uint32_t got = 0;
			REQUIRE(bpf_map_lookup_elem(fd, &k, &got) == 0);
			REQUIRE(got == u);
		}
		uint32_t mid = n / 2;
		REQUIRE(map.elem_delete(&mid) == 0);
		uint32_t zeroed = 1;
		REQUIRE(bpf_map_lookup_elem(fd, &mid, &zeroed) == 0);
		REQUIRE(zeroed == 0);
	}
	close(fd);
}
#endif