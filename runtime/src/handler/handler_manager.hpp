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
#include <atomic>
#include <cstring>
#include <functional>
#include <sched.h>
#include <variant>
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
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
// Architecture-neutral footprint guard: the default 6144-slot handler table
// must fit the smallest 2 MiB test segment with headroom on every arch. The
// exact per-slot size differs by target alignment (216 on x86_64), so the
// budget, not a per-arch byte count, is pinned.
static_assert(sizeof(handler_variant) * DEFAULT_MAX_FD_COUNT <=
	      2u * 1024 * 1024);

using handler_variant_allocator =
	allocator<handler_variant, managed_shared_memory::segment_manager>;

using handler_variant_vector =
	boost::interprocess::vector<handler_variant, handler_variant_allocator>;

// One spill cell. State under atomic_ref: 0 free, 1 claimed (writer may have
// died while filling), 2 ready to read. A killed writer leaks one cell, never
// serves stale contents; no pointer or heap state enters shared memory.
struct long_name_slot {
	uint32_t state = 0;
	char data[BPFTIME_LONG_NAME_LEN] = {};
};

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

	// Long-name spill pool; release returns a cell when its handler dies.
	int store_long_name(const char *src) noexcept
	{
		const std::size_t len = shm_name_length(src);
		if (len >= BPFTIME_LONG_NAME_LEN)
			return -ENAMETOOLONG;
		for (auto &slot : long_name_slots) {
			uint32_t expected = 0;
			if (!__atomic_compare_exchange_n(
				    &slot.state, &expected, 1, false,
				    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
				continue;
			std::memcpy(slot.data, src, len + 1);
			__atomic_store_n(&slot.state, 2, __ATOMIC_RELEASE);
			return static_cast<int>(&slot - long_name_slots);
		}
		return -ENOSPC;
	}
	void release_long_name(int idx) noexcept
	{
		if (idx >= 0) // -1 is the inline-name no-op case.
			__atomic_store_n(&long_name_slots[idx].state, 0,
					 __ATOMIC_RELEASE);
	}
	// Builtin load (not atomic_ref<const T>) so the const read also builds
	// with libc++; the acquire order matches store_long_name's release.
	const char *get_long_name(int idx) const noexcept
	{
		if (idx < 0 || static_cast<std::size_t>(idx) >=
					BPFTIME_LONG_NAME_SLOTS ||
		    __atomic_load_n(&long_name_slots[idx].state,
				    __ATOMIC_ACQUIRE) != 2)
			return nullptr;
		return long_name_slots[idx].data;
	}

	handler_manager(const handler_manager &) = delete;
	handler_manager(handler_manager &&) noexcept = default;
	handler_manager &operator=(const handler_manager &) = delete;
	handler_manager &operator=(handler_manager &&) noexcept = default;

	static constexpr uint64_t shm_abi_version =
		0x6270667400000000ULL ^ (sizeof(handler_variant) << 16) ^
		sizeof(long_name_slot) ^ sizeof(handler_variant_vector);
	bool abi_valid() const noexcept { return abi_version == shm_abi_version; }
    private:
	friend class shm_json_import;
	uint64_t abi_version = shm_abi_version;
	handler_variant_vector handlers;
	long_name_slot long_name_slots[BPFTIME_LONG_NAME_SLOTS] = {};
};
static_assert(shm_safe_type<handler_manager>);

} // namespace bpftime

#endif
