/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _HANDLER_MANAGER_HPP
#define _HANDLER_MANAGER_HPP
#include "bpftime_config.hpp"
#include "bpftime_shm_safe.hpp"
#include "spdlog/spdlog.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sched.h>
#include <variant>
#include <bpftime_shm.hpp>
#include <handler/link_handler.hpp>
#include <handler/prog_handler.hpp>
#include <handler/map_handler.hpp>
#include <handler/perf_event_handler.hpp>

namespace bpftime
{

struct unused_handler {};

constexpr const char *DEFAULT_GLOBAL_SHM_NAME = "bpftime_maps_shm";
constexpr const char *DEFAULT_GLOBAL_HANDLER_NAME = "bpftime_handler";
constexpr const char *DEFAULT_AGENT_CONFIG_NAME = "bpftime_runtime_config_v2";
// The "_v2" suffix marks the lock-free atomic slot layout. A segment left
// behind by the previous boost::interprocess::set build stores different
// objects under the old names, so the v2 names resolve to null and PID
// bookkeeping fails open instead of interpreting foreign memory as slots.
constexpr const char *DEFAULT_ALIVE_AGENT_PIDS_NAME =
	"bpftime_alive_agent_pids_v2";
constexpr const char *DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME =
	"bpftime_alive_syscall_server_pids_v2";
inline const char *get_global_shm_name()
{
	return get_agent_bootstrap_config().global_shm_name;
}

struct shm_remove {
	shm_remove()
	{
		shm_remove_segment(get_global_shm_name());
	}
	shm_remove(const char *name)
	{
		shm_remove_segment(name);
	}
	~shm_remove()
	{
		SPDLOG_INFO("Destroy shm {}", get_global_shm_name());
		shm_remove_segment(get_global_shm_name());
	}
};

using handler_variant =
	std::variant<unused_handler, bpf_map_handler, bpf_link_handler,
		     bpf_prog_handler, bpf_perf_event_handler>;
static_assert(shm_safe_type<handler_variant>);

using handler_variant_vector = shm_vector<handler_variant>;

// handler manager for keep bpf maps and progs fds
// This struct will be put on shared memory
class handler_manager {
    public:
	handler_manager(managed_shared_memory &mem, size_t max_fd_count);

	~handler_manager();

	const handler_variant &get_handler(int fd) const;

	const handler_variant &operator[](int idx) const;
	std::size_t size() const;

	int set_handler_at_empty_slot(handler_variant &&handler,
				      managed_shared_memory &memory);

	int set_handler(int fd, handler_variant &&handler,
			managed_shared_memory &memory);

	bool is_allocated(int fd) const;

	int find_minimal_unused_idx() const;

	void clear_id_at(int fd, managed_shared_memory &memory);

	void clear_all(managed_shared_memory &memory);

	handler_manager(const handler_manager &) = delete;
	handler_manager(handler_manager &&) noexcept = default;
	handler_manager &operator=(const handler_manager &) = delete;
	handler_manager &operator=(handler_manager &&) noexcept = default;

    private:
	friend class shm_json_import;
	handler_variant_vector handlers;
};
static_assert(shm_safe_type<handler_manager>);

} // namespace bpftime

#endif
