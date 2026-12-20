/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _FIX_HASHMAP_HPP
#define _FIX_HASHMAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/userspace/hash_table.hpp>
#include <bpf_map/map_common_def.hpp>
#include <algorithm>
#include <linux/bpf.h>

namespace bpftime
{

// Selects the per-cpu constructor (8-byte-strided CPU slices per value).
struct per_cpu_hash_tag {
};

// Preallocated fixed-slot hash map. Lru=false backs HASH/PERCPU_HASH,
// Lru=true the LRU variants; per-cpu instances store an 8-byte slice per
// CPU. Lookups are lock-free; writes take striped recovering mutexes.
template <bool Lru> class basic_hash_map_impl {
	basic_hash_table<Lru> map_impl;
	uint32_t _value_size;
	// Zero for plain hashes; also the per-cpu mode flag.
	uint32_t ncpu = 0;
	uint32_t slot_count = 0;

	uint32_t stride() const { return (_value_size + 7U) & ~7U; }
	bool is_percpu() const { return slot_count != 0; }

    public:
	const static bool should_lock = false;
	// BPF_MAP_TYPE_HASH / BPF_MAP_TYPE_LRU_HASH
	basic_hash_map_impl(managed_shared_memory &memory,
			    size_t num_buckets, size_t key_size,
			    size_t value_size)
	: map_impl(memory, num_buckets, key_size, value_size),
	  _value_size(value_size) {}
	// BPF_MAP_TYPE_PERCPU_HASH / BPF_MAP_TYPE_LRU_PERCPU_HASH
	basic_hash_map_impl(managed_shared_memory &memory, per_cpu_hash_tag,
			    size_t key_size, size_t value_size,
			    size_t max_entries, uint32_t cpus,
			    uint32_t slots = 0)
	: map_impl(memory, max_entries, key_size,
		   size_t((value_size + 7U) & ~7U) *
			   std::max(1u, slots > cpus ? slots : cpus)),
	  _value_size(value_size), ncpu(std::max(1u, cpus)),
	  slot_count(std::max(1u, slots > cpus ? slots : cpus)) {}

	void *elem_lookup(const void *key, int *err_out = nullptr)
{
	if (!is_percpu())
		return map_impl.elem_lookup(key, Lru);
	int cpu = my_sched_getcpu();
	if (key == nullptr) {
		if (err_out)
			*err_out = -ENOENT;
		return nullptr;
	}
	if (cpu < 0 || cpu >= (int)slot_count) {
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	void *base = map_impl.elem_lookup(key, true);
	if (base == nullptr) {
		if (err_out)
			*err_out = -ENOENT;
		return nullptr;
	}
	return static_cast<uint8_t *>(base) + size_t(stride()) * cpu;
}
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu)
{
	if (key == nullptr || cpu >= ncpu)
		return nullptr;
	void *base = map_impl.elem_lookup(key, true);
	if (base == nullptr)
		return nullptr;
	return static_cast<uint8_t *>(base) + size_t(stride()) * cpu;
}
	void *elem_lookup_userspace(const void *key) { return map_impl.elem_lookup(key); }

	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true)
{
	if (!is_percpu()) {
		if (!(flags == BPF_ANY || flags == BPF_EXIST || flags == BPF_NOEXIST))
			return -EINVAL;
		return map_impl.upsert(key, value, flags, from_syscall, 0,
				       _value_size);
	}
	if (!check_update_flags(flags))
		return -EINVAL;
	flags &= 0xFFFFFFFFULL;
	int cpu = my_sched_getcpu();
	if (cpu < 0 || cpu >= (int)slot_count)
		return -EINVAL;
	return map_impl.upsert(key, value, flags, false,
			       size_t(cpu) * stride(), _value_size);
}
	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags)
{
	if (!check_update_flags(flags))
		return -EINVAL;
	flags &= 0xFFFFFFFFULL;
	return map_impl.upsert(key, value, flags, true, 0,
			       size_t(stride()) * ncpu);
}

	long elem_delete(const void *key, bool from_syscall = true)
{
	// Per-cpu helper deletes never take the syscall (blocking) path.
	return map_impl.erase(key, nullptr,
			      is_percpu() ? false : from_syscall);
}
	long elem_delete_userspace(const void *key) { return map_impl.erase(key, nullptr, true); }

	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false)
{
	if (value_out == nullptr)
		return -EINVAL;
	return (int)map_impl.erase(key, value_out, from_syscall);
}
	long lookup_and_delete_userspace(const void *key, void *value_out,
					 bool from_syscall = true)
{
	if (value_out == nullptr)
		return -EINVAL;
	// Clamp the copy to value size when slots exceed ncpu.
	return map_impl.erase(key, value_out, from_syscall,
			      size_t(stride()) * ncpu);
}

	int map_get_next_key(const void *key, void *next_key) { return map_impl.map_get_next_key(key, next_key); }

	uint32_t get_value_size() const { return _value_size; }
	int getncpu() const { return ncpu; }
};

using hash_map_impl = basic_hash_map_impl<false>;
using lru_hash_map_impl = basic_hash_map_impl<true>;

// BPF_MAP_TYPE_HASH_OF_MAPS: 4-byte inner map ids in a preallocated
// hash_table (lock-free lookups, no Boost node allocation).
class hash_map_of_maps_impl {
	hash_table map_impl;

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
	long elem_delete(const void *key) { return map_impl.erase(key, nullptr, true); }
	int map_get_next_key(const void *key, void *next_key) { return map_impl.map_get_next_key(key, next_key); }
};

} // namespace bpftime
#endif
