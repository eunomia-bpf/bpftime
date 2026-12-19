/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _FIX_HASHMAP_HPP
#define _FIX_HASHMAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/bpftime_hash_map.hpp>
#include <bpf_map/map_common_def.hpp>

namespace bpftime
{

// Selects the per-cpu constructor (8-byte-strided CPU slices per value).
struct per_cpu_hash_tag {
};

// Preallocated fixed-slot hash map. Lru=false backs HASH/PERCPU_HASH,
// Lru=true the LRU variants; per-cpu instances store an 8-byte slice per
// CPU. Lookups are lock-free; writes take striped recovering mutexes.
template <bool Lru> class basic_hash_map_impl {
	basic_bpftime_hash_map<Lru> map_impl;
	uint32_t _value_size;
	// Zero for plain hashes; also the per-cpu mode flag.
	uint32_t ncpu = 0;
	uint32_t slot_count = 0;

	uint32_t stride() const
	{
		return (_value_size + 7U) & ~7U;
	}
	bool is_percpu() const
	{
		return slot_count != 0;
	}

    public:
	const static bool should_lock = false;
	// BPF_MAP_TYPE_HASH / BPF_MAP_TYPE_LRU_HASH
	basic_hash_map_impl(managed_shared_memory &memory,
			    size_t num_buckets, size_t key_size,
			    size_t value_size);
	// BPF_MAP_TYPE_PERCPU_HASH / BPF_MAP_TYPE_LRU_PERCPU_HASH
	basic_hash_map_impl(managed_shared_memory &memory, per_cpu_hash_tag,
			    size_t key_size, size_t value_size,
			    size_t max_entries, uint32_t cpus,
			    uint32_t slots = 0);

	void *elem_lookup(const void *key, int *err_out = nullptr);
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu);
	void *elem_lookup_userspace(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true);
	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags);

	long elem_delete(const void *key, bool from_syscall = true);
	long elem_delete_userspace(const void *key);

	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false);
	long lookup_and_delete_userspace(const void *key, void *value_out,
					 bool from_syscall = true);

	int map_get_next_key(const void *key, void *next_key);

	uint32_t get_value_size() const
	{
		return _value_size;
	}
	int getncpu() const
	{
		return ncpu;
	}
};

using hash_map_impl = basic_hash_map_impl<false>;
using lru_hash_map_impl = basic_hash_map_impl<true>;

// BPF_MAP_TYPE_HASH_OF_MAPS: 4-byte inner map ids in a preallocated
// bpftime_hash_map (lock-free lookups, no Boost node allocation).
class hash_map_of_maps_impl {
	bpftime_hash_map map_impl;

    public:
	static constexpr bool should_lock = false;
	hash_map_of_maps_impl(managed_shared_memory &memory,
			      uint32_t key_size, uint32_t max_entries,
			      uint32_t /*flags*/)
		: map_impl(memory, max_entries, key_size, sizeof(int))
	{
	}

	void *elem_lookup(const void *key)
	{
		int map_id = 0;
		if (!map_impl.elem_lookup_copy(key, &map_id))
			return nullptr;
		return (void *)((uint64_t)map_id);
	}
	// Copy the id under the slot generation check; slots are recycled.
	void *elem_lookup_userspace(const void *key)
	{
		static thread_local int snapshot;
		// A missing key or a stored 0 both mean "no inner map".
		if (!map_impl.elem_lookup_copy(key, &snapshot) ||
		    snapshot == 0)
			return nullptr;
		return &snapshot;
	}
	// Helper updates/deletes are rejected by the handler.
	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		if (flags > 2 /* BPF_EXIST */)
			return -EINVAL;
		return map_impl.upsert(key, value, flags, true, 0,
				       sizeof(int));
	}
	long elem_delete(const void *key)
	{
		return map_impl.erase(key, nullptr, true);
	}
	int map_get_next_key(const void *key, void *next_key)
	{
		return map_impl.map_get_next_key(key, next_key);
	}
};

} // namespace bpftime
#endif
