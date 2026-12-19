/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _STACK_TRACE_MAP_HPP
#define _STACK_TRACE_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace bpftime
{
namespace stack_trace_map
{
// Bucket hash; implemented in the no_std Rust core so helper, syscall and
// test paths share one byte-identical mixing function.
static inline uint64_t hash_stack_frames(const uint64_t *frames, size_t count)
{
	return bpftime_rs_hash_stack_frames(frames, count);
}
} // namespace stack_trace_map

// Flat pre-allocated direct-indexed stack-trace table. The lock-free slot
// pool, tagged free list and BPF_F_REUSE_STACKID / BPF_F_FAST_STACK_CMP
// semantics live in the no_std Rust core; this adapter owns only the two
// fixed-size SHM vectors and the per-call descriptor.
class stack_trace_map_impl {
	static constexpr uint32_t EMPTY_SLOT = UINT32_MAX;
	uint32_t max_entries = 0, max_stack_entries = 0, pool_size = 0;
	uint64_vec buckets;
	uint64_vec slots;
	uint64_t free_head = 0; // (ABA tag << 32) | head slot index

	bpftime_rs_stack_trace_map descriptor() const noexcept
	{
		return bpftime_rs_stack_trace_map{
			max_entries, max_stack_entries, pool_size,
			max_stack_entries + 1,
			reinterpret_cast<uint32_t *>(
				const_cast<uint64_t *>(buckets.data())),
			const_cast<uint64_t *>(slots.data()),
			const_cast<uint64_t *>(&free_head)
		};
	}
	long checked_index(const void *key) const noexcept
	{
		if (key == nullptr)
			return -EINVAL;
		uint32_t i = *static_cast<const uint32_t *>(key);
		return i < max_entries ? long(i) : -ENOENT;
	}
	int remove(const void *key, void *value_out) noexcept
	{
		long index = checked_index(key);
		if (index < 0)
			return static_cast<int>(index);
		auto h = descriptor();
		return static_cast<int>(bpftime_rs_stacktrace_remove(
			&h, static_cast<uint32_t>(index),
			static_cast<uint64_t *>(value_out)));
	}

    public:
	static constexpr bool should_lock = false;
	stack_trace_map_impl(boost::interprocess::managed_shared_memory &memory,
			     uint32_t key_size, uint32_t value_size,
			     uint32_t max_entries_)
		: buckets(memory.get_segment_manager()),
		  slots(memory.get_segment_manager())
	{
		if (key_size != sizeof(uint32_t) ||
		    value_size % sizeof(uint64_t) != 0 ||
		    max_entries_ == 0 || max_entries_ > UINT32_MAX - 64)
			return;
		max_stack_entries = value_size / sizeof(uint64_t);
		uint32_t stride = 0;
		uint64_t slots_bytes = 0;
		if (bpftime_rs_stacktrace_layout(
			    max_entries_, max_stack_entries, &pool_size,
			    &stride, &slots_bytes) != 1)
			return;
		max_entries = max_entries_;
		// Sole fixed-size SHM allocations; the Rust core initializes
		// every bucket to EMPTY and chains the slot free list.
		buckets.resize(max_entries, EMPTY_SLOT);
		slots.resize(size_t(pool_size) * stride, 0);
		auto h = descriptor();
		bpftime_rs_stacktrace_init(
			&h, max_entries, max_stack_entries, pool_size, stride,
			reinterpret_cast<uint32_t *>(buckets.data()),
			slots.data(), &free_head);
	}
	void *elem_lookup(const void *key) noexcept
	{
		long index = checked_index(key);
		if (index < 0)
			return nullptr;
		auto h = descriptor();
		return bpftime_rs_stacktrace_lookup(
			&h, static_cast<uint32_t>(index));
	}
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
	int map_get_next_key(const void *key, void *next_key) noexcept
	{
		if (next_key == nullptr)
			return -EINVAL;
		auto h = descriptor();
		return static_cast<int>(bpftime_rs_stacktrace_next_key(
			&h, static_cast<const uint32_t *>(key),
			static_cast<uint32_t *>(next_key)));
	}
	int fill_stack_trace(const uint64_t *frames, size_t count,
			     bool discard_old_one,
			     bool compare_only_by_hash) noexcept
	{
		if (max_entries == 0)
			return -EINVAL;
		auto h = descriptor();
		return static_cast<int>(bpftime_rs_stacktrace_fill(
			&h, frames, count, discard_old_one ? 1u : 0u,
			compare_only_by_hash ? 1u : 0u));
	}
};
} // namespace bpftime
#endif
