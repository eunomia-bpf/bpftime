/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_map/map_common_def.hpp"
#include "linux/bpf.h"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <bpf_map/userspace/per_cpu_array_map.hpp>
#include <cerrno>
#include <unistd.h>

namespace bpftime
{

per_cpu_array_map_impl::per_cpu_array_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t value_size,
	uint32_t max_entries, uint32_t ncpu, uint32_t slots)
	: data(memory.get_segment_manager()), ncpu(ncpu),
	  slot_count(slots > ncpu ? (int)slots : (int)ncpu),
	  value_size(value_size), max_ent(max_entries)
{
	data.resize(size_t(max_entries) * slot_count * stride());
}

per_cpu_array_map_impl::per_cpu_array_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t value_size,
	uint32_t max_entries)
	: per_cpu_array_map_impl(memory, value_size, max_entries,
				 bpftime_possible_cpus(),
				 bpftime_vcpu_slot_count())
{
}

void *per_cpu_array_map_impl::elem_lookup(const void *key, int *err_out)
{
	return ensure_on_current_cpu<void *>([&](int cpu) -> void * {
		if (key == nullptr) {
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		if (cpu < 0 || cpu >= slot_count) {
			if (err_out)
				*err_out = -EINVAL;
			return nullptr;
		}
		uint32_t key_val = *(uint32_t *)key;
		if (key_val >= max_ent) {
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		return data_at(key_val, cpu);
	});
}

void *per_cpu_array_map_impl::elem_lookup_on_cpu(const void *key,
						  uint32_t cpu)
{
	if (key == nullptr || *(const uint32_t *)key >= max_ent ||
	    cpu >= (uint32_t)ncpu)
		return nullptr;
	return data_at(*(const uint32_t *)key, cpu);
}

long per_cpu_array_map_impl::elem_update(const void *key, const void *value,
					 uint64_t flags)
{
	if (!check_update_flags(flags))
		return -EINVAL;
	return ensure_on_current_cpu<long>([&](int cpu) -> long {
		if (key == nullptr)
			return -ENOENT;
		if (cpu < 0 || cpu >= slot_count)
			return -EINVAL;
		uint32_t key_val = *(uint32_t *)key;
		if (key_val < max_ent && flags == BPF_NOEXIST)
			return -EEXIST;
		if (key_val >= max_ent)
			return -E2BIG;
		std::copy((uint8_t *)value, (uint8_t *)value + value_size,
			  data_at(key_val, cpu));
		return 0;
	});
}

long per_cpu_array_map_impl::elem_delete(const void *key)
{
	(void)key;
	SPDLOG_DEBUG("Deleting of per cpu array is not supported");
	return -EINVAL;
}

int per_cpu_array_map_impl::map_get_next_key(const void *key, void *next_key)
{
	// Not found
	if (key == nullptr || *(uint32_t *)key >= max_ent) {
		*(uint32_t *)next_key = 0;
		return 0;
	}
	uint32_t deref_key = *(uint32_t *)key;
	// Last element
	if (deref_key == max_ent - 1)
		return -ENOENT;
	auto key_val = *(uint32_t *)key;
	*(uint32_t *)next_key = key_val + 1;
	return 0;
}

void *per_cpu_array_map_impl::elem_lookup_userspace(const void *key)
{
	if (key == nullptr)
		return nullptr;
	uint32_t key_val = *(uint32_t *)key;
	if (key_val >= max_ent)
		return nullptr;
	return data_at(key_val, 0);
}

long per_cpu_array_map_impl::elem_update_userspace(const void *key,
						   const void *value,
						   uint64_t flags)
{
	if (!check_update_flags(flags))
		return -EINVAL;
	if (key == nullptr)
		return -ENOENT;
	uint32_t key_val = *(uint32_t *)key;
	if (key_val < max_ent && flags == BPF_NOEXIST)
		return -EEXIST;
	if (key_val >= max_ent)
		return -E2BIG;
	std::copy((uint8_t *)value,
		  (uint8_t *)value + size_t(ncpu) * stride(),
		  data_at(key_val, 0));
	return 0;
}

long per_cpu_array_map_impl::elem_delete_userspace(const void *key)
{
	(void)key;
	// element delete is not supported by per cpu array
	SPDLOG_DEBUG("Element delete is not supported by per cpu array");
	return -EINVAL;
}

} // namespace bpftime
