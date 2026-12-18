/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PER_CPU_HASH_MAP_HPP
#define _BPFTIME_PER_CPU_HASH_MAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/bpftime_hash_map.hpp>
#include <bpf_map/map_common_def.hpp>
#include <cstdint>

namespace bpftime
{

template <bool Lru> class basic_per_cpu_hash_map_impl {
	basic_bpftime_hash_map<Lru> impl;
	uint32_t value_size;
	int ncpu;
	int slot_count;
	// Per-CPU values are 8-byte aligned, the layout the bpf syscall uses.
	uint32_t stride() const { return (value_size + 7U) & ~7U; }

    public:
	const static bool should_lock = false;

	basic_per_cpu_hash_map_impl(boost::interprocess::managed_shared_memory &memory,
			      uint32_t key_size, uint32_t value_size,
			      uint32_t max_entries);
	basic_per_cpu_hash_map_impl(boost::interprocess::managed_shared_memory &memory,
			      uint32_t key_size, uint32_t value_size,
			      uint32_t max_entries, int ncpu, int slot_count = 0);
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
	long lookup_and_delete_userspace(const void *key, void *value,
					 bool from_syscall = true);
	uint32_t get_value_size() const
	{
		return value_size;
	}
	int getncpu() const
	{
		return ncpu;
	}
};
using per_cpu_hash_map_impl = basic_per_cpu_hash_map_impl<false>;
using lru_per_cpu_hash_map_impl = basic_per_cpu_hash_map_impl<true>;

} // namespace bpftime

#endif
