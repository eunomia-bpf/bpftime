/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "stack_trace_map.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
using namespace bpftime;

static constexpr uint32_t SPARE_SLOTS = 64;

static bool frames_equal(const uint64_t *s, uint32_t n,
			 const uint64_t *frames, bool by_hash) noexcept
{
	return by_hash ||
	       (uint32_t(__atomic_load_n(&s[0], __ATOMIC_RELAXED)) == n &&
		(n == 0 || std::memcmp(s + 1, frames,
				       n * sizeof(uint64_t)) == 0));
}

stack_trace_map_impl::stack_trace_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t key_size,
	uint32_t value_size, uint32_t max_entries_)
	: max_entries(max_entries_),
	  max_stack_entries(value_size / sizeof(uint64_t)),
	  buckets(memory.get_segment_manager()),
	  slots(memory.get_segment_manager())
{
	if (key_size != sizeof(uint32_t) ||
	    value_size % sizeof(uint64_t) != 0 || max_entries == 0 ||
	    max_entries > UINT32_MAX - SPARE_SLOTS) {
		max_entries = 0;
		return;
	}
	pool_size = max_entries + SPARE_SLOTS;
	size_t stride = size_t(max_stack_entries) + 1;
	if (pool_size > SIZE_MAX / stride) {
		max_entries = 0;
		return;
	}
	// Sole fixed-size SHM allocations; word 0 chains free slots to EMPTY.
	buckets.resize(max_entries, EMPTY_SLOT);
	slots.resize(size_t(pool_size) * stride, 0);
	for (uint32_t i = 0; i < pool_size; ++i)
		slot(i)[0] = i + 1 < pool_size ? i + 1 : EMPTY_SLOT;
}

uint32_t stack_trace_map_impl::alloc_slot() noexcept
{
	uint64_t old = __atomic_load_n(&free_head, __ATOMIC_ACQUIRE), desired;
	uint32_t idx, next;
	do {
		idx = static_cast<uint32_t>(old);
		if (idx == EMPTY_SLOT)
			return EMPTY_SLOT;
		// idx is preallocated and never unmapped; a racing pop only
		// fails the tagged CAS below, so this load cannot fault.
		next = static_cast<uint32_t>(__atomic_load_n(&slot(idx)[0], __ATOMIC_RELAXED));
		desired = (old & 0xffffffff00000000ULL) + (uint64_t(1) << 32);
	} while (!__atomic_compare_exchange_n(&free_head, &old,
						 desired | next, false,
						 __ATOMIC_ACQ_REL,
						 __ATOMIC_ACQUIRE));
	return idx;
}

void stack_trace_map_impl::free_slot(uint32_t idx) noexcept
{
	uint64_t old = __atomic_load_n(&free_head, __ATOMIC_ACQUIRE), desired;
	do {
		__atomic_store_n(&slot(idx)[0], static_cast<uint64_t>(static_cast<uint32_t>(old)), __ATOMIC_RELAXED);
		desired = (old & 0xffffffff00000000ULL) + (uint64_t(1) << 32);
	} while (!__atomic_compare_exchange_n(&free_head, &old,
						 desired | idx, false,
						 __ATOMIC_ACQ_REL,
						 __ATOMIC_ACQUIRE));
}

void *stack_trace_map_impl::elem_lookup(const void *key) noexcept
{
	long index = checked_index(key);
	if (index < 0)
		return nullptr;
	uint32_t idx = static_cast<uint32_t>(
		__atomic_load_n(&buckets[index], __ATOMIC_ACQUIRE));
	return idx == EMPTY_SLOT ? nullptr : slot(idx) + 1;
}

int stack_trace_map_impl::remove(const void *key, void *value_out) noexcept
{
	long index = checked_index(key);
	if (index < 0)
		return static_cast<int>(index);
	uint32_t old_idx = static_cast<uint32_t>(__atomic_exchange_n(
		&buckets[index], EMPTY_SLOT, __ATOMIC_ACQ_REL));
	if (old_idx == EMPTY_SLOT)
		return -ENOENT;
	// The zero-padded tail matches kernel bpf_stackmap_extract semantics.
	if (value_out && max_stack_entries > 0)
		std::memcpy(value_out, slot(old_idx) + 1,
			    size_t(max_stack_entries) * sizeof(uint64_t));
	free_slot(old_idx);
	return 0;
}

int stack_trace_map_impl::map_get_next_key(const void *key,
					   void *next_key) noexcept
{
	if (next_key == nullptr)
		return -EINVAL;
	size_t start = 0;
	if (key != nullptr) {
		long index = checked_index(key);
		if (index < 0)
			return static_cast<int>(index);
		start = size_t(index) + 1;
	}
	for (size_t i = start; i < size_t(max_entries); ++i) {
		if (__atomic_load_n(&buckets[i], __ATOMIC_ACQUIRE) !=
		    EMPTY_SLOT) {
			*static_cast<uint32_t *>(next_key) = uint32_t(i);
			return 0;
		}
	}
	return -ENOENT;
}

int stack_trace_map_impl::fill_stack_trace(
	const uint64_t *frames, size_t count, bool discard_old_one,
	bool compare_only_by_hash) noexcept
{
	if (max_entries == 0)
		return -EINVAL;
	uint32_t id = uint32_t(
		stack_trace_map::hash_stack_frames(frames, count) %
		max_entries);
	uint32_t n = uint32_t(std::min(count, size_t(max_stack_entries)));
	uint32_t cur = static_cast<uint32_t>(
		__atomic_load_n(&buckets[id], __ATOMIC_ACQUIRE));
	if (cur != EMPTY_SLOT) {
		if (frames_equal(slot(cur), n, frames, compare_only_by_hash))
			return id;
		// Kernel: without BPF_F_REUSE_STACKID a collision returns -EEXIST.
		if (!discard_old_one)
			return -EEXIST;
	}
	uint32_t new_idx = alloc_slot();
	if (new_idx == EMPTY_SLOT)
		return -E2BIG;
	uint64_t *s = slot(new_idx);
	__atomic_store_n(&s[0], uint64_t(n), __ATOMIC_RELAXED);
	if (n > 0)
		std::memcpy(s + 1, frames, n * sizeof(uint64_t));
	if (n < max_stack_entries)
		std::memset(s + 1 + n, 0,
			    size_t(max_stack_entries - n) * sizeof(uint64_t));
	if (!discard_old_one) {
		uint64_t expected = EMPTY_SLOT;
		if (__atomic_compare_exchange_n(&buckets[id], &expected,
						new_idx, false,
						__ATOMIC_ACQ_REL,
						__ATOMIC_ACQUIRE))
			return id;
		free_slot(new_idx);
		return frames_equal(slot(static_cast<uint32_t>(expected)), n,
				   frames, compare_only_by_hash)
			       ? id
			       : -EEXIST;
	}
	uint32_t old_idx = static_cast<uint32_t>(__atomic_exchange_n(
		&buckets[id], new_idx, __ATOMIC_ACQ_REL));
	if (old_idx != EMPTY_SLOT)
		free_slot(old_idx);
	return id;
}
