// SPDX-License-Identifier: MIT
#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "../common_def.hpp"

using namespace bpftime;

TEST_CASE("Array backing survives fd close and reuse", "[array_lifetime]")
{
	::shm_remove remover{ std::string(agent_config()->global_shm_name) };
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	constexpr int fd = 1201;
	const bpf_map_attr attr{ .type = int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
				 .key_size = 4,
				 .value_size = 8,
				 .max_ents = 2 };
	REQUIRE(bpftime_maps_create(fd, "retained", attr) == fd);
	auto *data=static_cast<uint64_t *>(bpftime_get_array_map_raw_data(fd));REQUIRE(data);
	{
		auto retained = bpftime_map_retain(fd);
		REQUIRE(retained);
		uint32_t key = 0;
		uint64_t value = 123;
		REQUIRE(bpftime_map_update_elem(fd,&key, &value, 0) == 0);
		bpftime_close(fd);
		REQUIRE(bpftime_maps_create(fd, "replacement", attr) == fd);
		REQUIRE(data[key] == 123);
		data[key] = 456;
		REQUIRE(*static_cast<const uint64_t *>(
				bpftime_map_lookup_elem(fd, &key)) == 0);
		bpftime_map_release(retained);
		bpftime_close(fd);
	}
	bpftime_destroy_global_shm();
}

TEST_CASE("Array port preserves validation results", "[array_lifetime][percpu]")
{
	test_global_shm segment("array_empty");
	for (unsigned size : { 0u, 1u }) {
		int fd=bpftime_maps_create(7,"empty",{.type=2,.key_size=4,.value_size=size,.max_ents=1-size});
        uint32_t zero=0;
        if(fd>=0){
            REQUIRE(bpftime_get_array_map_raw_data(fd)==nullptr);
            REQUIRE(bpftime_map_lookup_elem(fd,&zero)==nullptr);
            REQUIRE(bpftime_map_update_elem(fd,&zero,&zero,0)==-EINVAL);
            bpftime_close(fd);
        }else REQUIRE((fd==-EINVAL||errno==EINVAL));
	}

	alignas(8) uint8_t data[16] = {};
	uint32_t key = 2, value = 1;
	int err = 123;
	REQUIRE(bpftime_runtime_rs_array_elem_lookup(data, 4, 4, 2, 0, 0, &key,
						     0, nullptr,
						     &err) == nullptr);
	REQUIRE(err == 123);
	REQUIRE(bpftime_runtime_rs_array_elem_update(
			data, 1, 4, 2, 1, 1, nullptr, &value, 0, 0) == -ENOENT);
	REQUIRE(bpftime_runtime_rs_array_elem_update(
			data, 1, 4, 2, 1, 1, nullptr, &value, 3, 0) == -EINVAL);
	key = 0;
	for (uint32_t kind : { 3U, 4U }) {
		REQUIRE(bpftime_runtime_rs_array_elem_lookup(
				nullptr, kind, 4, 2, 0, 0, &key, 0, nullptr,
				&err) == nullptr);
		REQUIRE(bpftime_runtime_rs_array_elem_lookup_userspace(nullptr, kind, 4,
			2, 0, 0, &key) == nullptr);
	}
	REQUIRE(bpftime_runtime_rs_array_elem_lookup_userspace(data, 1, 4,
		2, 0, 0, &key) == nullptr);
}
