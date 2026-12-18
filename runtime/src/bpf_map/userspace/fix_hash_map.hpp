/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _FIX_HASHMAP_HPP
#define _FIX_HASHMAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/map_common_def.hpp>
#include <bpf_map/bpftime_hash_map.hpp>

namespace bpftime
{

// Preallocated fixed-slot hash map. Lru=false backs BPF_MAP_TYPE_HASH;
// Lru=true backs BPF_MAP_TYPE_LRU_HASH with age-based eviction inside the
// same slot pool. Both keep should_lock = false: lookups are lock-free and
// writes take the basic_bpftime_hash_map striped recovering mutexes.
template <bool Lru> class basic_hash_map_impl {
	basic_bpftime_hash_map<Lru> map_impl;
	uint32_t _value_size;

    public:
	const static bool should_lock = false;
	basic_hash_map_impl(managed_shared_memory &memory,
			    size_t num_buckets, size_t key_size,
			    size_t value_size);

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true);

	long elem_delete(const void *key, bool from_syscall = true);

	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false);

	int map_get_next_key(const void *key, void *next_key);

	uint32_t get_value_size() const
	{
		return _value_size;
	}
};

using hash_map_impl = basic_hash_map_impl<false>;
using lru_hash_map_impl = basic_hash_map_impl<true>;

} // namespace bpftime
#endif
