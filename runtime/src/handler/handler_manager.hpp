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
#include <boost/interprocess/interprocess_fwd.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sched.h>
#include <variant>
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#include <boost/interprocess/containers/string.hpp>
#include <bpftime_shm.hpp>
#include <handler/link_handler.hpp>
#include <handler/prog_handler.hpp>
#include <handler/map_handler.hpp>
#include <handler/perf_event_handler.hpp>

#include "bpftime_flat_shm.hpp"

// Opaque flat ctrl mapping owned by the no_std Rust core (bpftime_runtime_rs.h).

namespace bpftime
{
using managed_shared_memory = boost::interprocess::managed_shared_memory;
using char_allocator = boost::interprocess::allocator<
	char, boost::interprocess::managed_shared_memory::segment_manager>;
using boost_shm_string =
	boost::interprocess::basic_string<char, std::char_traits<char>,
					  char_allocator>;

struct unused_handler {};

using boost::interprocess::allocator;
using boost::interprocess::vector;

constexpr const char *DEFAULT_GLOBAL_SHM_NAME = "bpftime_maps_shm";
constexpr const char *DEFAULT_GLOBAL_HANDLER_NAME = "bpftime_handler";
constexpr const char *DEFAULT_AGENT_CONFIG_NAME = "bpftime_runtime_config_v2";
// Alive-PID bookkeeping moved to the flat Rust-owned <prefix>_state segment.

// The handler_manager itself lives in Boost shared memory, whose allocator
// rejects raw pointers, so the writable flat ctrl mapping of this process is
// bound through these process-local entry points by bpftime_shm. The opaque
// struct lives in the global namespace (bpftime_runtime_rs.h), hence the ::
// qualifier.
void bind_process_flat_ctrl(::bpftime_rs_ctrl_segment *ctrl) noexcept;
void clear_process_flat_ctrl() noexcept;
inline const char *get_global_shm_name()
{
	return get_agent_bootstrap_config().global_shm_name;
}

struct shm_remove {
	shm_remove()
	{
		boost::interprocess::shared_memory_object::remove(
			get_global_shm_name());
		flat_shm_layout::unlink_prefix(get_global_shm_name());
	}
	shm_remove(const char *name)
	{
		boost::interprocess::shared_memory_object::remove(name);
		flat_shm_layout::unlink_prefix(name);
	}
	~shm_remove()
	{
		SPDLOG_INFO("Destroy shm {}", get_global_shm_name());
		boost::interprocess::shared_memory_object::remove(
			get_global_shm_name());
		flat_shm_layout::unlink_prefix(get_global_shm_name());
	}
};

using handler_variant =
	std::variant<unused_handler, bpf_map_handler, bpf_link_handler,
		     bpf_prog_handler, bpf_perf_event_handler>;
static_assert(shm_safe_type<handler_variant>);

using handler_variant_allocator =
	allocator<handler_variant, managed_shared_memory::segment_manager>;

using handler_variant_vector =
	boost::interprocess::vector<handler_variant, handler_variant_allocator>;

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
