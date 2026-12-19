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
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <variant>
#include <string>
#include <vector>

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

TEST_CASE("open_fake_fd refuses and closes fds beyond the handler table")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	env_var_guard max_fd_guard("BPFTIME_MAX_FD_COUNT");
	const char *seg_name = "bpftime_open_fake_fd_bounds_test_shm";
	shm_name_guard.set(seg_name);
	max_fd_guard.set(std::to_string(TEST_FD_COUNT));

	// Declared before shm so it removes the segment after shm is gone,
	// also when a REQUIRE below fails.
	struct shm_remove_guard {
		const char *name;
		~shm_remove_guard()
		{
			shared_memory_object::remove(name);
		}
	} remove_guard{ seg_name };
	bpftime_shm shm(seg_name, shm_open_type::SHM_REMOVE_AND_CREATE);

	// Push the process fd number space past the handler pool so the next
	// open() returns a value larger than manager->size()
	std::vector<int> held_fds;
	int last_fd = 0;
	while (last_fd <= static_cast<int>(TEST_FD_COUNT)) {
		int fd = open("/dev/null", O_RDONLY);
		REQUIRE(fd >= 0);
		held_fds.push_back(fd);
		last_fd = fd;
	}

	int fake_fd = shm.open_fake_fd();
	REQUIRE(fake_fd == -ENOSPC);

	// The refused fd must have been closed rather than leaked: the next
	// open must reuse exactly the number that was refused
	int probe_fd = open("/dev/null", O_RDONLY);
	REQUIRE(probe_fd == last_fd + 1);
	close(probe_fd);

	// Fds still below the pool size must keep working
	int low_fd = open("/dev/null", O_RDONLY);
	REQUIRE(low_fd >= 0);
	close(low_fd);
	for (int fd : held_fds) {
		close(fd);
	}
}

TEST_CASE("handler name limits and long-name spill pool")
{
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	const char *seg_name = "bpftime_name_length_test_shm";
	shm_name_guard.set(seg_name);
	shm_remove remove_guard{ seg_name };
	bpftime_shm shm(seg_name, shm_open_type::SHM_REMOVE_AND_CREATE);
	auto *manager = shm.get_manager();

	// Hard inline limits reject and leave no partial handler behind.
	REQUIRE(shm.add_bpf_map(10,
				std::string(BPFTIME_HANDLER_NAME_LEN, 'm')
					.c_str(),
				bpf_map_attr{}) == -ENAMETOOLONG);
	REQUIRE(shm.add_uprobe(11, getpid(),
			       std::string(BPFTIME_MODULE_NAME_LEN, 'x')
				       .c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	REQUIRE(std::holds_alternative<unused_handler>(
		manager->get_handler(10)));
	REQUIRE(std::holds_alternative<unused_handler>(
		manager->get_handler(11)));

	// The 1456-byte mangled CUTLASS kernel symbol spills and reads back.
	const std::string long_func(1456, 'k');
	REQUIRE(shm.add_kprobe(12, long_func.c_str(), 0, false, 0) == 12);
	const auto &kp = std::get<kprobe_perf_event_data>(
		std::get<bpf_perf_event_handler>(manager->get_handler(12))
			.data);
	REQUIRE(kp.long_name_idx >= 0);
	REQUIRE(std::string(manager->get_long_name(kp.long_name_idx)) ==
		long_func);

	// Beyond the pool cell is rejected; closing the handler reuses the slot.
	REQUIRE(shm.add_kprobe(14,
			       std::string(BPFTIME_LONG_NAME_LEN, 'h')
				       .c_str(),
			       0, false, 0) == -ENAMETOOLONG);
	shm.close_fd(12);
	REQUIRE(shm.add_kprobe(12, long_func.c_str(), 0, false, 0) == 12);
}
