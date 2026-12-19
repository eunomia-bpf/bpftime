#include "catch2/catch_message.hpp"
#include "../common_def.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <bpf_map/userspace/per_cpu_hash_map.hpp>
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_handler.hpp"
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

// map_init external-map gating regression. The runtime test binary links the
// real kernel-user attach library in the same process, so the ops table is
// process-global and shared between cases; this guard restores each touched
// entry on teardown instead of leaking a test double.
static int third_party_alloc_calls = 0;
static int third_party_alloc_last_id = -1;
static int third_party_test_alloc(int id, const char *, bpf_map_attr)
{
	third_party_alloc_calls++;
	third_party_alloc_last_id = id;
	return 0;
}

static int relocated_builtin_alloc_calls = 0;
static int relocated_builtin_test_alloc(int id, const char *, bpf_map_attr)
{
	relocated_builtin_alloc_calls++;
	return 0;
}

struct map_ops_table_guard {
	int map_type;
	bpftime_map_ops saved;
	map_ops_table_guard(int t) : map_type(t), saved(bpftime_get_map_ops(t))
	{
	}
	~map_ops_table_guard()
	{
		bpftime_register_map_ops(map_type, &saved);
	}
};

static void set_external_map_optin(bool enabled)
{
	runtime_config cfg;
	cfg.allow_non_buildin_map_types = enabled;
	bpftime_set_runtime_config(std::move(cfg));
}

TEST_CASE("Third-party external map is rejected without the opt-in")
{
	constexpr int third_party_type = 2001;
	struct bpftime::shm_remove remover(SHM_NAME);
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	auto manager = segment.construct<handler_manager>(HANDLER_NAME)(
		segment, DEFAULT_MAX_FD_COUNT);
	auto &manager_ref = *manager;

	set_external_map_optin(false);
	third_party_alloc_calls = 0;

	map_ops_table_guard guard(third_party_type);
	bpftime_map_ops ops{ .alloc_map = third_party_test_alloc };
	REQUIRE(bpftime_register_map_ops(third_party_type, &ops) == 0);

	int res = manager_ref.set_handler(
		1,
		bpf_map_handler(1, third_party_type, 4, 8, 1024, 0,
				"third_party_rejected", segment),
		segment);
	REQUIRE(res == -EOPNOTSUPP);
	REQUIRE(third_party_alloc_calls == 0);
}

TEST_CASE(
	"Third-party external map initializes through alloc_map when opted in")
{
	constexpr int third_party_type = 2002;
	struct bpftime::shm_remove remover(SHM_NAME);
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	auto manager = segment.construct<handler_manager>(HANDLER_NAME)(
		segment, DEFAULT_MAX_FD_COUNT);
	auto &manager_ref = *manager;

	set_external_map_optin(true);
	third_party_alloc_calls = 0;
	third_party_alloc_last_id = -1;

	map_ops_table_guard guard(third_party_type);
	bpftime_map_ops ops{ .alloc_map = third_party_test_alloc };
	REQUIRE(bpftime_register_map_ops(third_party_type, &ops) == 0);

	int res = manager_ref.set_handler(
		1,
		bpf_map_handler(1, third_party_type, 4, 8, 1024, 0,
				"third_party_alloc", segment),
		segment);
	REQUIRE(res == 1);
	REQUIRE(third_party_alloc_calls == 1);
	REQUIRE(third_party_alloc_last_id == 1);
}

TEST_CASE(
	"Relocated kernel-user built-in map works without the external-map opt-in")
{
	const int builtin_type =
		(int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY;
	struct bpftime::shm_remove remover(SHM_NAME);
	managed_shared_memory segment(create_only, SHM_NAME, 1 << 21);
	auto manager = segment.construct<handler_manager>(HANDLER_NAME)(
		segment, DEFAULT_MAX_FD_COUNT);
	auto &manager_ref = *manager;

	// The relocated built-in allowlist admits this type even though the
	// generic third-party opt-in stays off.
	set_external_map_optin(false);
	relocated_builtin_alloc_calls = 0;

	map_ops_table_guard guard(builtin_type);
	bpftime_map_ops ops{ .alloc_map = relocated_builtin_test_alloc };
	REQUIRE(bpftime_register_map_ops(builtin_type, &ops) == 0);

	int res = manager_ref.set_handler(
		1,
		bpf_map_handler(1, builtin_type, 4, 8, 1024, 0,
				"relocated_builtin", segment),
		segment);
	REQUIRE(res == 1);
	REQUIRE(relocated_builtin_alloc_calls == 1);
}
