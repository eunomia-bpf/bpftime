/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <algorithm>
#include <cerrno>
#include <linux/bpf.h>

static bool is_good_update_flag(uint64_t flags)
{
	return flags == BPF_ANY || flags == BPF_EXIST || flags == BPF_NOEXIST;
}

namespace bpftime
{

template <bool Lru>
basic_hash_map_impl<Lru>::basic_hash_map_impl(managed_shared_memory &memory,
					       size_t num_buckets,
					       size_t key_size,
					       size_t value_size)
	: map_impl(memory, num_buckets, key_size, value_size),
	  _value_size(value_size)
{
}

template <bool Lru>
basic_hash_map_impl<Lru>::basic_hash_map_impl(
	managed_shared_memory &memory, per_cpu_hash_tag, size_t key_size,
	size_t value_size, size_t max_entries, uint32_t cpus, uint32_t slots)
	: map_impl(memory, max_entries, key_size,
		   size_t((value_size + 7U) & ~7U) *
			   std::max(1u, slots > cpus ? slots : cpus)),
	  _value_size(value_size), ncpu(std::max(1u, cpus)),
	  slot_count(std::max(1u, slots > cpus ? slots : cpus))
{
	SPDLOG_DEBUG(
		"Initializing per cpu hash, key size {}, value size {}, ncpu {}, slots {}",
		key_size, value_size, ncpu, slot_count);
}

template <bool Lru>
void *basic_hash_map_impl<Lru>::elem_lookup(const void *key, int *err_out)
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

template <bool Lru>
void *basic_hash_map_impl<Lru>::elem_lookup_on_cpu(const void *key,
						    uint32_t cpu)
{
	if (key == nullptr || cpu >= ncpu)
		return nullptr;
	void *base = map_impl.elem_lookup(key, true);
	if (base == nullptr)
		return nullptr;
	return static_cast<uint8_t *>(base) + size_t(stride()) * cpu;
}

template <bool Lru>
void *basic_hash_map_impl<Lru>::elem_lookup_userspace(const void *key)
{
	return map_impl.elem_lookup(key);
}

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_update(const void *key,
					   const void *value,
					   uint64_t flags, bool from_syscall)
{
	if (!is_percpu()) {
		if (!is_good_update_flag(flags))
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

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_update_userspace(
	const void *key, const void *value, uint64_t flags)
{
	if (!check_update_flags(flags))
		return -EINVAL;
	flags &= 0xFFFFFFFFULL;
	return map_impl.upsert(key, value, flags, true, 0,
			       size_t(stride()) * ncpu);
}

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_delete(const void *key, bool from_syscall)
{
	// Per-cpu helper deletes never take the syscall (blocking) path.
	return map_impl.erase(key, nullptr,
			      is_percpu() ? false : from_syscall);
}

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_delete_userspace(const void *key)
{
	return map_impl.erase(key, nullptr, true);
}

template <bool Lru>
int basic_hash_map_impl<Lru>::lookup_and_delete(const void *key,
						void *value_out,
						bool from_syscall)
{
	if (value_out == nullptr)
		return -EINVAL;
	return (int)map_impl.erase(key, value_out, from_syscall);
}

template <bool Lru>
long basic_hash_map_impl<Lru>::lookup_and_delete_userspace(
	const void *key, void *value_out, bool from_syscall)
{
	if (value_out == nullptr)
		return -EINVAL;
	// Clamp the copy to value size when slots exceed ncpu.
	return map_impl.erase(key, value_out, from_syscall,
			      size_t(stride()) * ncpu);
}

template <bool Lru>
int basic_hash_map_impl<Lru>::map_get_next_key(const void *key,
						void *next_key)
{
	return map_impl.map_get_next_key(key, next_key);
}

template class basic_hash_map_impl<false>;
template class basic_hash_map_impl<true>;

} // namespace bpftime
