/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "stack_trace_map.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
using namespace bpftime;

stack_trace_map_impl::stack_trace_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t key_size,
	uint32_t value_size, uint32_t max_entries)
	: max_entries(max_entries),
	  max_stack_entries(value_size / sizeof(uint64_t)),
	  buffer(memory.get_segment_manager())
{
	if (key_size != sizeof(uint32_t) ||
	    value_size % sizeof(uint64_t) != 0 || max_entries == 0) {
		this->max_entries = 0;
		return;
	}
	// Sole SHM allocation: zeroed fixed slots (0 header = empty); later
	// operations never touch the segment allocator.
	buffer.resize(size_t(max_entries) * (size_t(max_stack_entries) + 1), 0);
}

void *stack_trace_map_impl::elem_lookup(const void *key)
{
	long index = checked_index(key);
	if (index < 0)
		return nullptr;
	uint64_t *s = slot(index);
	if (__atomic_load_n(s, __ATOMIC_ACQUIRE) == 0)
		return nullptr;
	// Frames stay zero-padded beyond the recorded count.
	return s + 1;
}

// Stripe-held delete; value_out applies the kernel bpf_stackmap_extract
// (delete=true) copy-and-zero-fill semantics when non-null.
int stack_trace_map_impl::remove_locked(const void *key, void *value_out,
					bool from_syscall)
{
	long index = checked_index(key);
	if (index < 0)
		return static_cast<int>(index);
	return with_robust_shm_lock(
		true, from_syscall, stripes[index % LOCK_STRIPES],
		[&]() -> int {
			uint64_t *s = slot(index);
			if (__atomic_load_n(s, __ATOMIC_ACQUIRE) == 0)
				return -ENOENT;
			if (value_out && max_stack_entries > 0)
				std::memcpy(value_out, s + 1,
					    size_t(max_stack_entries) *
						    sizeof(uint64_t));
			__atomic_store_n(s, uint64_t(0), __ATOMIC_RELEASE);
			return 0;
		},
		"stack_trace_map_delete");
}

int stack_trace_map_impl::fill_stack_trace(const uint64_t *frames,
					   size_t count, bool discard_old_one,
					   bool compare_only_by_hash) noexcept
{
	// No allocation here: every slot is preallocated at map creation,
	// so nothing on this path throws across the JIT frames.
	uint32_t id = static_cast<uint32_t>(
		stack_trace_map::hash_stack_frames(frames, count) %
		max_entries);
	// Hot helper path: trylock only; contention fails open with -EBUSY.
	robust_shm_trylock_guard guard(stripes[id % LOCK_STRIPES]);
	if (!guard.owns_lock())
		return -EBUSY;
	uint64_t *s = slot(id), *dst = s + 1;
	uint32_t n = static_cast<uint32_t>(
		std::min(count, static_cast<size_t>(max_stack_entries)));
	uint64_t cur = __atomic_load_n(s, __ATOMIC_ACQUIRE);
	if (cur != 0) {
		bool equals =
			compare_only_by_hash ||
			(cur - 1 == n &&
			 (n == 0 ||
			  std::memcmp(dst, frames, n * sizeof(uint64_t)) == 0));
		if (equals)
			return id;
		// Kernel bpf_get_stackid(): no BPF_F_REUSE_STACKID on a
		// collision means -EEXIST and the original entry is kept.
		if (!discard_old_one)
			return -EEXIST;
	}
	uint32_t zero_end = cur == 0 ? max_stack_entries
				     : std::min<uint32_t>(cur - 1,
							  max_stack_entries);
	__atomic_store_n(s, uint64_t(0), __ATOMIC_RELEASE);
	if (n > 0)
		std::memcpy(dst, frames, n * sizeof(uint64_t));
	if (n < zero_end)
		std::memset(dst + n, 0,
			    size_t(zero_end - n) * sizeof(uint64_t));
	// One release store publishes count + filled state atomically.
	__atomic_store_n(s, uint64_t(n) + 1, __ATOMIC_RELEASE);
	return id;
}
