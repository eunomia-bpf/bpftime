#include "catch2/catch_message.hpp"
#include "../common_def.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <bpf_map/userspace/per_cpu_hash_map.hpp>
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_handler.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <bpf_map/map_common_def.hpp>
#include "catch2/internal/catch_run_context.hpp"
#include <algorithm>
#include <random>
#include <map>

using namespace boost::interprocess;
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

static uint64_t fake_resolved_thread_count = 0;

static uint64_t get_fake_map_thread_count(int)
{
	return fake_resolved_thread_count;
}

TEST_CASE("Test basic operations of external hash map ops")
{
	struct bpftime::shm_remove remover(SHM_NAME);
	// The side that creates the mapping
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	// Use default max_fd_count for tests
	const size_t test_max_fd_count = DEFAULT_MAX_FD_COUNT;
	auto manager =
		segment.construct<handler_manager>(HANDLER_NAME)(segment, test_max_fd_count);
	auto &manager_ref = *manager;

	// update the ops to use the external map
	bpftime::runtime_config runtime_config;
	runtime_config.allow_non_buildin_map_types = true;
	bpftime_set_runtime_config(std::move(runtime_config));

	cpp_map.clear();

	bpftime_map_ops map_ops{
		.elem_lookup = elem_lookup_static,
		.elem_update = elem_update_static,
	};

	int res = manager_ref.set_handler(1,
					  bpf_map_handler(1, test_map_type, 4,
							  8, 1024, 0, "hash1",
							  segment),
					  segment);
	REQUIRE(res == 1);

	REQUIRE(bpftime_register_map_ops(test_map_type, &map_ops) == 0);
	// test insert
	auto &map_handler = std::get<bpf_map_handler>(manager_ref[1]);
	for (uint64_t i = 0; i < 100; i++) {
		uint32_t key = i;
		uint64_t value = i;
		map_handler.map_update_elem(&key, &value, 0);
	}

	// test lookup
	for (uint64_t i = 0; i < 100; i++) {
		uint32_t key = i;
		auto val = *(uint64_t *)(map_handler.map_lookup_elem(&key));
		REQUIRE(val == i);
		spdlog::debug("val for {} = {:x}", i, val);
	}
}

TEST_CASE(
	"Per-GPU-thread array userspace size uses the resolved map thread count",
	"[maps]")
{
	// The NV attach backend resolves the build count from
	// BPFTIME_MAP_GPU_THREAD_COUNT and reports it through the map ops'
	// get_map_thread_count, mirroring the implementation's
	// get_max_thread_count(). Stand in for that backend here and prove the
	// runtime sizes userspace values from the resolved count rather than
	// the map attribute.
	constexpr uint32_t value_size = 8;
	constexpr uint64_t attr_thread_count = 3;
	constexpr uint64_t resolved_thread_count = 7;

	REQUIRE(setenv("BPFTIME_MAP_GPU_THREAD_COUNT", "7", 1) == 0);
	bpftime::runtime_config config = construct_runtime_config_from_env();
	unsetenv("BPFTIME_MAP_GPU_THREAD_COUNT");
	REQUIRE(config.has_map_gpu_thread_count);
	REQUIRE(config.map_gpu_thread_count == resolved_thread_count);
	config.allow_non_buildin_map_types = true;
	bpftime_set_runtime_config(std::move(config));
	fake_resolved_thread_count = resolved_thread_count;

	struct bpftime::shm_remove remover(SHM_NAME);
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	auto manager = segment.construct<handler_manager>(
		HANDLER_NAME)(segment, DEFAULT_MAX_FD_COUNT);
	auto &manager_ref = *manager;

	bpftime_map_ops gpu_ops{
		.get_map_thread_count = get_fake_map_thread_count,
	};
	REQUIRE(bpftime_register_map_ops(
			(int)bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP,
			&gpu_ops) == 0);

	bpf_map_attr device_attr{};
	device_attr.type = (int)bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP;
	device_attr.key_size = 4;
	device_attr.value_size = value_size;
	device_attr.max_ents = 1024;
	// Deliberately disagree with the resolved count to prove the attribute
	// is no longer trusted for the userspace value size.
	device_attr.gpu_thread_count = attr_thread_count;
	REQUIRE(manager_ref.set_handler(1,
					bpf_map_handler(1, "pergputd_array",
							segment, device_attr),
					segment) == 1);
	const auto &device_map = std::get<bpf_map_handler>(manager_ref[1]);
	REQUIRE(device_map.get_userspace_value_size() ==
		value_size * resolved_thread_count);

	// No GPU backend registers the host type, so the runtime keeps the
	// attribute as its fallback instead of calling a null ops slot.
	bpf_map_attr host_attr{};
	host_attr.type =
		(int)bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP;
	host_attr.key_size = 4;
	host_attr.value_size = value_size;
	host_attr.max_ents = 1024;
	host_attr.gpu_thread_count = attr_thread_count;
	REQUIRE(manager_ref.set_handler(2,
					bpf_map_handler(2, "pergputd_host",
							segment, host_attr),
					segment) == 2);
	const auto &host_map = std::get<bpf_map_handler>(manager_ref[2]);
	REQUIRE(host_map.get_userspace_value_size() ==
		value_size * attr_thread_count);
}

static bool external_alloc_was_called = false;
static int record_external_alloc(int, const char *, bpf_map_attr)
{
	external_alloc_was_called = true;
	return 0;
}

static bool gpu_builtin_alloc_was_called = false;
static int record_gpu_builtin_alloc(int, const char *, bpf_map_attr)
{
	gpu_builtin_alloc_was_called = true;
	return 0;
}

TEST_CASE(
	"External map types stay opt-in while relocated GPU built-ins are allowed",
	"[maps]")
{
	// BPFTIME_ALLOW_EXTERNAL_MAPS is deliberately unset. A registered
	// third-party allocator must not run and its map has to be rejected,
	// whereas a relocated GPU built-in keeps dispatching to the ops its
	// attach backend self-registered.
	unsetenv("BPFTIME_ALLOW_EXTERNAL_MAPS");
	bpftime::runtime_config config;
	REQUIRE(config.allow_non_buildin_map_types == false);
	bpftime_set_runtime_config(std::move(config));

	constexpr int third_party_map_type = 1999;
	external_alloc_was_called = false;
	gpu_builtin_alloc_was_called = false;

	bpftime_map_ops external_ops{
		.alloc_map = record_external_alloc,
	};
	bpftime_map_ops gpu_ops{
		.alloc_map = record_gpu_builtin_alloc,
	};
	REQUIRE(bpftime_register_map_ops(third_party_map_type, &external_ops) ==
		0);
	REQUIRE(bpftime_register_map_ops(
			(int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP,
			&gpu_ops) == 0);

	struct bpftime::shm_remove remover(SHM_NAME);
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	auto manager = segment.construct<handler_manager>(
		HANDLER_NAME)(segment, DEFAULT_MAX_FD_COUNT);
	auto &manager_ref = *manager;

	// (a) A registered third-party type is rejected before its allocator
	// runs while the opt-in is off.
	bpf_map_attr external_attr{};
	external_attr.type = third_party_map_type;
	external_attr.key_size = 4;
	external_attr.value_size = 8;
	external_attr.max_ents = 1024;
	REQUIRE(manager_ref.set_handler(1,
					bpf_map_handler(1, "third_party_map",
							segment, external_attr),
					segment) == -EOPNOTSUPP);
	REQUIRE(external_alloc_was_called == false);

	// (b) A relocated GPU built-in is created without the opt-in, and its
	// backend-registered allocator actually runs.
	bpf_map_attr gpu_attr{};
	gpu_attr.type = (int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP;
	gpu_attr.key_size = 4;
	gpu_attr.value_size = 8;
	gpu_attr.max_ents = 1024;
	REQUIRE(manager_ref.set_handler(2,
					bpf_map_handler(2, "gpu_array_map",
							segment, gpu_attr),
					segment) == 2);
	REQUIRE(gpu_builtin_alloc_was_called == true);
}
