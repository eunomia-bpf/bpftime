/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _STACK_TRACE_MAP_HPP
#define _STACK_TRACE_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

class stack_trace_map_impl {
	static constexpr uint32_t EMPTY_SLOT = UINT32_MAX;
	uint32_t max_entries = 0, max_stack_entries = 0, pool_size = 0;
	uint64_vec buckets;
	uint64_vec slots;
	uint64_t free_head = 0; // (ABA tag << 32) | head slot index
	uint64_t *slot(uint32_t i) const noexcept
	{
		return const_cast<uint64_t *>(slots.data()) +
		       size_t(i) * (size_t(max_stack_entries) + 1);
	}
	long checked_index(const void *key) const noexcept
	{
		if (key == nullptr)
			return -EINVAL;
		uint32_t i = *static_cast<const uint32_t *>(key);
		return i < max_entries ? long(i) : -ENOENT;
	}
	uint32_t alloc_slot() noexcept;
	void free_slot(uint32_t idx) noexcept;
	int remove(const void *key, void *value_out) noexcept;

    public:
	static constexpr bool should_lock = false;
	stack_trace_map_impl(boost::interprocess::managed_shared_memory &memory,
			     uint32_t key_size, uint32_t value_size,
			     uint32_t max_entries);
	void *elem_lookup(const void *key) noexcept;
	long elem_update(const void *, const void *, uint64_t)
	{
		SPDLOG_ERROR("You can't update a stack trace map");
		return -ENOTSUP;
	}
	long elem_delete(const void *key, bool = false) noexcept
	{
		return remove(key, nullptr);
	}
	int lookup_and_delete(const void *key, void *value_out,
			      bool = false) noexcept
	{
		return remove(key, value_out);
	}
	int map_get_next_key(const void *key, void *next_key) noexcept;
	int fill_stack_trace(const uint64_t *frames, size_t count,
			     bool discard_old_one,
			     bool compare_only_by_hash) noexcept;
};
} // namespace bpftime
#endif
