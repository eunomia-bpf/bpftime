/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PER_CPU_ARRAY_MAP_HPP
#define _BPFTIME_PER_CPU_ARRAY_MAP_HPP
#include "bpf_map/map_common_def.hpp"
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#include <boost/interprocess/containers/vector.hpp>

#include <cstdint>
namespace bpftime
{

class per_cpu_array_map_impl {
	bytes_vec data;

	int ncpu;
	int slot_count;
	uint32_t value_size;
	uint32_t max_ent;
	// Per-CPU values are 8-byte aligned, the layout the bpf syscall uses.
	uint32_t stride() const { return (value_size + 7U) & ~7U; }
	uint8_t *data_at(size_t idx, size_t cpu)
	{
		return data.data() + (idx * slot_count + cpu) * stride();
	}

    public:
	const static bool should_lock = false;

	per_cpu_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t value_size, uint32_t max_entries, uint32_t ncpu,
		uint32_t slot_count = 0);
	per_cpu_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t value_size, uint32_t max_entries);

	void *elem_lookup(const void *key, int *err_out = nullptr);

	// bpf_map_lookup_percpu_elem: the value of key on a given CPU.
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	void *elem_lookup_userspace(const void *key);

	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags);

	long elem_delete_userspace(const void *key);
	int getncpu() const
	{
		return ncpu;
	}
};
} // namespace bpftime

#endif
