// SPDX-License-Identifier: MIT
#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm_internal.hpp"
#include "../common_def.hpp"

using namespace bpftime;

TEST_CASE("Array backing survives fd close and reuse", "[array_lifetime]")
{
	::shm_remove remover{ std::string(get_global_shm_name()) };
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	constexpr int fd = 1201;
	const bpf_map_attr attr{ .type = int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
				 .key_size = 4,
				 .value_size = 8,
				 .max_ents = 2 };
	REQUIRE(bpftime_maps_create(fd, "retained", attr) == fd);
	auto &shm = shm_holder.global_shared_memory;
	{
		auto retained = shm.retain_array_map(fd);
		REQUIRE(retained);
		uint32_t key = 0;
		uint64_t value = 123;
		REQUIRE(retained->elem_update(&key, &value, 0) == 0);
		bpftime_close(fd);
		REQUIRE(bpftime_maps_create(fd, "replacement", attr) == fd);
		REQUIRE(*static_cast<uint64_t *>(retained->elem_lookup(&key)) == 123);
		*static_cast<uint64_t *>(retained->elem_lookup(&key)) = 456;
		REQUIRE(*static_cast<const uint64_t *>(
				bpftime_map_lookup_elem(fd, &key)) == 0);
		retained.reset();
		bpftime_close(fd);
	}
	bpftime_destroy_global_shm();
}

TEST_CASE("Array port preserves validation results", "[array_lifetime][percpu]")
{
	test_managed_shm segment("array_empty", 65536);
	for (unsigned size : { 0u, 1u }) {
		bpf_map_handler empty(0, int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
				      4, size, 1 - size, 0, "empty", segment.shm);
		REQUIRE(empty.map_init(segment.shm) == 0);
		uint32_t zero = 0;
		REQUIRE((*empty.try_get_array_map_impl())->get_raw_data() == nullptr);
		REQUIRE(empty.map_lookup_elem(&zero) == nullptr);
		REQUIRE(empty.map_update_elem(&zero, &zero, 0) == -EINVAL);
		empty.map_free(segment.shm);
	}

	alignas(8) uint8_t data[16] = {};
	uint32_t key = 2, value = 1;
	int err = 123;
	REQUIRE(bpftime_runtime_rs_array_elem_lookup(data, 4, 4, 2, 0, 0,
		&key, 0, nullptr, &err, bpftime_is_prog_fd, nullptr) == nullptr);
	REQUIRE(err == 123);
	REQUIRE(bpftime_runtime_rs_array_elem_update(data, 1, 4, 2, 1, 1,
		nullptr, &value, 0, 0, bpftime_is_prog_fd, bpftime_bump_async_prog_array_gen, nullptr) == -ENOENT);
	REQUIRE(bpftime_runtime_rs_array_elem_update(data, 1, 4, 2, 1, 1,
		nullptr, &value, 3, 0, bpftime_is_prog_fd, bpftime_bump_async_prog_array_gen, nullptr) == -EINVAL);
	key = 0;
	for (uint32_t kind : { 3U, 4U }) {
		REQUIRE(bpftime_runtime_rs_array_elem_lookup(nullptr, kind, 4, 2, 0, 0,
			&key, 0, nullptr, &err, bpftime_is_prog_fd, nullptr) == nullptr);
		REQUIRE(bpftime_runtime_rs_array_elem_lookup_userspace(nullptr, kind, 4,
			2, 0, 0, &key) == nullptr);
	}
	REQUIRE(bpftime_runtime_rs_array_elem_lookup_userspace(data, 1, 4,
		2, 0, 0, &key) == nullptr);

	// Link the old ABI as well as exercising the unified entry points above.
	uint32_t pair[] = { 7, 8 };
	REQUIRE(bpftime_runtime_rs_array_update(data, 4, 1, &key, &value, 0) == 0);
	REQUIRE(bpftime_runtime_rs_array_lookup(data, 4, 1, &key) == data);
	REQUIRE(bpftime_runtime_rs_percpu_update_userspace(data, 4, 1, 2, 2,
		&key, pair, 0) == 0);
	REQUIRE(bpftime_runtime_rs_percpu_update(data, 4, 1, 2, &key,
		&value, 4, 0, 1) == 0);
	REQUIRE(bpftime_runtime_rs_percpu_lookup(data, 4, 1, 2, &key, 1,
		&err) == data + 4);
	REQUIRE(bpftime_runtime_rs_percpu_lookup_bounded(data, 4, 1, 2, 1,
		&key, 1) == nullptr);
	int32_t slot = -1;
	auto *word = bpftime_runtime_rs_i32_slot(&slot, 1, 0);
	REQUIRE(word == &slot);
	bpftime_runtime_rs_i32_store_release(word, 42);
	REQUIRE(slot == 42);
}
