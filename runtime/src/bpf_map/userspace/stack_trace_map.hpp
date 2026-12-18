/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _STACK_TRACE_MAP_HPP
#define _STACK_TRACE_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <robust_shm_mutex.hpp>
#include <cstdint>
namespace bpftime
{
namespace stack_trace_map
{
static inline uint64_t hash_stack_frames(const uint64_t *frames, size_t count)
{
	auto combine = [](uint64_t seed, uint64_t v) {
		return seed ^ (v + 0x9e3779b97f4a7c15ULL + (seed << 6) +
			       (seed >> 2));
	};
	uint64_t seed = combine(0, count);
	for (size_t i = 0; i < count; ++i)
		seed = combine(seed, frames[i]);
	return seed;
}
} // namespace stack_trace_map
// Kernel-style (kernel/bpf/stackmap.c) preallocated table: one contiguous SHM
// uint64_vec of fixed slots ([0] = 0 empty or count + 1 filled, [1..] =
// zero-padded frames); no allocation after construction, lock-free lookups,
// striped self-healing mutexes on writes (trylock, -EBUSY on contention).
class stack_trace_map_impl {
	static constexpr size_t LOCK_STRIPES = 64;
	uint32_t max_entries, max_stack_entries;
	mutable robust_shm_recovering_mutex stripes[LOCK_STRIPES];
	uint64_vec buffer;
	uint64_t *slot(uint32_t i) const noexcept
	{
		return const_cast<uint64_t *>(buffer.data()) +
		       size_t(i) * (size_t(max_stack_entries) + 1);
	}
	long checked_index(const void *key) const
	{
		if (key == nullptr)
			return -EINVAL;
		uint32_t index = *static_cast<const uint32_t *>(key);
		return index < max_entries ? index : -ENOENT;
	}
	int remove_locked(const void *key, void *value_out, bool from_syscall);

    public:
	// Per-bucket stripes replace the handler's global map_lock.
	static constexpr bool should_lock = false;
	stack_trace_map_impl(boost::interprocess::managed_shared_memory &memory,
			     uint32_t key_size, uint32_t value_size,
			     uint32_t max_entries);
	void *elem_lookup(const void *key);
	long elem_update(const void *, const void *, uint64_t)
	{
		SPDLOG_ERROR("You can't update a stack trace map");
		return -ENOTSUP;
	}
	long elem_delete(const void *key, bool from_syscall = true)
	{
		return remove_locked(key, nullptr, from_syscall);
	}
	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false)
	{
		return remove_locked(key, value_out, from_syscall);
	}
	int map_get_next_key(const void *, void *)
	{
		SPDLOG_ERROR(
			"get_next_key is not supported by stack_trace_map");
		return -ENOTSUP;
	}
	int fill_stack_trace(const uint64_t *frames, size_t count,
			     bool discard_old_one,
			     bool compare_only_by_hash) noexcept;
};
} // namespace bpftime
#endif
