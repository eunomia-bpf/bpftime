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
		// Direct implementation access bypasses the public API's MPK window.
		shm_write_window_guard window(shm);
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

TEST_CASE("Retained array backing frees the map lock with the map",
	  "[array_lifetime]")
{
	::shm_remove remover{ std::string(get_global_shm_name()) };
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	boost::interprocess::managed_shared_memory observer(
		boost::interprocess::open_only, get_global_shm_name());
	constexpr int fd = 1202;
	const bpf_map_attr attr{ .type = int(bpf_map_type::BPF_MAP_TYPE_ARRAY),
				 .key_size = 4,
				 .value_size = 8,
				 .max_ents = 2 };
	auto &shm = shm_holder.global_shared_memory;
	// Create and close once so the descriptor slot exists before measuring.
	REQUIRE(bpftime_maps_create(fd, "warmup", attr) == fd);
	bpftime_close(fd);
	const auto free_before = observer.get_free_memory();
	REQUIRE(bpftime_maps_create(fd, "retained", attr) == fd);
	{
		shm_write_window_guard window(shm);
		auto retained = shm.retain_array_map(fd);
		REQUIRE(retained);
		// The descriptor goes first, so the retained reference is the
		// last one and its release frees the map.
		bpftime_close(fd);
		retained.reset();
	}
	CHECK(observer.get_free_memory() == free_before);
	bpftime_destroy_global_shm();
}
