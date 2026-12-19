/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"

#include "bpftime_shm_internal.hpp"
#include "handler/link_handler.hpp"
#include "handler/handler_manager.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <variant>

using namespace boost::interprocess;
using namespace bpftime;

namespace
{
constexpr size_t TEST_FD_COUNT = 128;

struct env_var_guard {
	const char *name;
	std::string old_value;
	bool had_value;

	explicit env_var_guard(const char *env_name)
		: name(env_name), old_value(), had_value(getenv(env_name) !=
							   nullptr)
	{
		if (had_value) {
			old_value = getenv(env_name);
		}
	}

	void set(const std::string &value)
	{
		setenv(name, value.c_str(), 1);
	}

	~env_var_guard()
	{
		if (had_value) {
			setenv(name, old_value.c_str(), 1);
		} else {
			unsetenv(name);
		}
	}
};
} // namespace

TEST_CASE("handler_manager rejects out-of-range fds without corrupting shm")
{
	const char *seg_name = "bpftime_handler_bounds_test_shm";
	shared_memory_object::remove(seg_name);
	managed_shared_memory segment(create_only, seg_name, 1 << 20);
	handler_manager manager(segment, TEST_FD_COUNT);

	REQUIRE(manager.set_handler(0, bpf_link_handler(0, 0), segment) == 0);

	// Out-of-range writes must fail instead of writing past the pool
	REQUIRE(manager.set_handler(static_cast<int>(TEST_FD_COUNT),
				    bpf_link_handler(0, 0), segment) ==
		-ENOSPC);
	REQUIRE(manager.set_handler(static_cast<int>(TEST_FD_COUNT) + 1,
				    bpf_link_handler(0, 0), segment) ==
		-ENOSPC);
	REQUIRE(manager.set_handler(-1, bpf_link_handler(0, 0), segment) ==
		-ENOSPC);

	// The in-range slot must still hold the original handler
	REQUIRE(std::holds_alternative<bpf_link_handler>(
		manager.get_handler(0)));

	// Out-of-range reads must return the unused sentinel, not read past
	// the end of the pool
	REQUIRE(std::holds_alternative<unused_handler>(
		manager.get_handler(static_cast<int>(TEST_FD_COUNT))));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager.get_handler(-1)));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager[static_cast<int>(TEST_FD_COUNT)]));
	REQUIRE(std::holds_alternative<unused_handler>(manager[-1]));

	shared_memory_object::remove(seg_name);
}

TEST_CASE("standalone handle allocation stops at the handler table bound")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	env_var_guard max_fd_guard("BPFTIME_MAX_FD_COUNT");
	const char *seg_name = "bpftime_slot_allocation_bounds_test_shm";
	shm_name_guard.set(seg_name);
	max_fd_guard.set(std::to_string(TEST_FD_COUNT));

	struct shm_remove_guard {
		const char *name;
		~shm_remove_guard()
		{
			shared_memory_object::remove(name);
		}
	} remove_guard{ seg_name };
	bpftime_shm shm(seg_name, shm_open_type::SHM_REMOVE_AND_CREATE);

	// Negative-fd creation only reserves shared-memory slots, so filling
	// the pool must neither open nor leak any OS descriptors.
	bpf_map_attr attr {
		.type = static_cast<int>(bpf_map_type::BPF_MAP_TYPE_ARRAY),
		.key_size = sizeof(uint32_t),
		.value_size = sizeof(uint32_t),
		.max_ents = 1
	};
	int expected = static_cast<int>(TEST_FD_COUNT) - 1;
	for (int allocated = 3; allocated < static_cast<int>(TEST_FD_COUNT);
	     ++allocated) {
		int fd = shm.add_bpf_map(-1, "bounds_map", attr);
		REQUIRE(fd == expected--);
	}
	// Slots 3..127 were handed out from the high end downward.
	REQUIRE(expected == 2);

	// The pool is full: allocation fails with -ENOSPC instead of
	// returning an index outside the handler table.
	int overflow_fd = shm.add_bpf_map(-1, "bounds_overflow", attr);
	REQUIRE(overflow_fd == -ENOSPC);

	// An explicit out-of-range fd is still rejected by the manager.
	REQUIRE(shm.add_bpf_map(static_cast<int>(TEST_FD_COUNT),
				"bounds_explicit", attr) == -ENOSPC);
}
