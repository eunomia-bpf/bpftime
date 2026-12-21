#include <spdlog/spdlog.h>
#include "catch2/catch_message.hpp"
#include "../common_def.hpp"
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <bpf_map/map_common_def.hpp>
#include "catch2/internal/catch_run_context.hpp"
#include <algorithm>
#include <random>
#include <map>
using namespace bpftime;

static const test_shm_name SHM_NAME("BPFTIME_TEST_ENTERNAL_MAP_SHM");
static const char *HANDLER_NAME = "my_handler";
static const int test_map_type = 2000;

static std::map<uint32_t, uint64_t> cpp_map;

static void *elem_lookup_static(int id, const void *key, bool from_syscall)
{
	auto k = *(uint32_t *)key;
	auto it = cpp_map.find(k);
	if (it == cpp_map.end())
		return nullptr;
	return &it->second;
}

static long elem_update_static(int id, const void *key, const void *value,
			       uint64_t flags, bool from_syscall)
{
	auto k = *(uint32_t *)key;
	auto v = *(uint32_t *)value;
	cpp_map[k] = v;
	return 0;
}

TEST_CASE("Test basic operations of external hash map ops")
{
	test_global_shm fixture(SHM_NAME);
	// update the ops to use the external map
	bpftime::runtime_config runtime_config;
	runtime_config.allow_non_buildin_map_types = true;
	bpftime_set_runtime_config(std::move(runtime_config));

	cpp_map.clear();

	bpftime_map_ops map_ops{
		.elem_lookup = elem_lookup_static,
		.elem_update = elem_update_static,
	};

	REQUIRE(bpftime_register_map_ops(test_map_type,&map_ops)==0);
    const int map_handler=bpftime_maps_create(7,"map_handler",{.type=int(test_map_type),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(1024),.flags=0}); REQUIRE(map_handler==7);
	for (uint64_t i = 0; i < 100; i++) {
		uint32_t key = i;
		uint64_t value = i;
		bpftime_map_update_elem_with_origin(map_handler, &key, &value, 0, false);
	}

	// test lookup
	for (uint64_t i = 0; i < 100; i++) {
		uint32_t key = i;
		auto val = *(uint64_t *)(bpftime_map_lookup_elem_with_origin(map_handler, &key, false));
		REQUIRE(val == i);
	}
}
