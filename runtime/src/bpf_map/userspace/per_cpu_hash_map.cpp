/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_map/map_common_def.hpp"
#include "linux/bpf.h"
#include "platform_utils.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cstring>
#include <vector>
#include <bpf_map/userspace/per_cpu_hash_map.hpp>
#include <cerrno>
#include <unistd.h>

namespace bpftime
{
template <bool Lru>
basic_per_cpu_hash_map_impl<Lru>::basic_per_cpu_hash_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t key_size,
	uint32_t value_size, uint32_t max_entries)
	: basic_per_cpu_hash_map_impl(memory, key_size, value_size, max_entries,
				bpftime_possible_cpus(),
				bpftime_vcpu_slot_count())
{
}

template <bool Lru>
basic_per_cpu_hash_map_impl<Lru>::basic_per_cpu_hash_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t key_size,
	uint32_t value_size, uint32_t max_entries, int ncpu, int slots)
	: impl(memory, max_entries, key_size,
	       size_t((value_size + 7U) & ~7U) *
		       std::max(1, slots > ncpu ? slots : ncpu)),
	  value_size(value_size), ncpu(std::max(1, ncpu)),
	  slot_count(std::max(1, slots > ncpu ? slots : ncpu))
{
	SPDLOG_DEBUG(
		"Initializing per cpu hash, key size {}, value size {}, ncpu {}, slots {}",
		key_size, value_size, this->ncpu, this->slot_count);
}

template <bool Lru>
void *basic_per_cpu_hash_map_impl<Lru>::elem_lookup(const void *key)
{
	int cpu = my_sched_getcpu();
	if (key == nullptr) {
		errno = ENOENT;
		return nullptr;
	}
	if (cpu < 0 || cpu >= slot_count) {
		errno = EINVAL;
		return nullptr;
	}
	void *base = impl.elem_lookup(key, true);
	if (base == nullptr) {
		errno = ENOENT;
		return nullptr;
	}
	return static_cast<uint8_t *>(base) + size_t(stride()) * cpu;
}

template <bool Lru>
void *basic_per_cpu_hash_map_impl<Lru>::elem_lookup_on_cpu(const void *key,
							   uint32_t cpu)
{
	if (key == nullptr || cpu >= (uint32_t)ncpu)
		return nullptr;
	void *base = impl.elem_lookup(key, true);
	if (base == nullptr)
		return nullptr;
	return static_cast<uint8_t *>(base) + size_t(stride()) * cpu;
}

template <bool Lru>
long basic_per_cpu_hash_map_impl<Lru>::elem_update(const void *key, const void *value,
					uint64_t flags)
{
	if (!check_update_flags(flags))
		return -1;
	flags &= 0xFFFFFFFFULL;
	int cpu = my_sched_getcpu();
	if (cpu < 0 || cpu >= slot_count) {
		errno = EINVAL;
		return -1;
	}
	return impl.upsert(key, value, flags, false, size_t(cpu) * stride(),
			   value_size);
}

template <bool Lru>
long basic_per_cpu_hash_map_impl<Lru>::elem_delete(const void *key)
{
	return impl.erase(key, nullptr, false);
}

template <bool Lru>
int basic_per_cpu_hash_map_impl<Lru>::map_get_next_key(const void *key, void *next_key)
{
	return impl.map_get_next_key(key, next_key);
}

template <bool Lru>
void *basic_per_cpu_hash_map_impl<Lru>::elem_lookup_userspace(const void *key)
{
	void *base = impl.elem_lookup(key);
	if (base == nullptr) {
		errno = ENOENT;
		return nullptr;
	}
	return base;
}

template <bool Lru>
long basic_per_cpu_hash_map_impl<Lru>::elem_update_userspace(const void *key,
						  const void *value,
						  uint64_t flags)
{
	if (!check_update_flags(flags))
		return -1;
	flags &= 0xFFFFFFFFULL;
	return impl.upsert(key, value, flags, true, 0,
			   size_t(stride()) * ncpu);
}

template <bool Lru>
long basic_per_cpu_hash_map_impl<Lru>::elem_delete_userspace(const void *key)
{
	return impl.erase(key, nullptr, true);
}

template <bool Lru>
long basic_per_cpu_hash_map_impl<Lru>::lookup_and_delete_userspace(const void *key,
							void *value,
							bool from_syscall)
{
	if (value == nullptr) {
		errno = EINVAL;
		return -1;
	}
	if (slot_count <= ncpu)
		return impl.erase(key, value, from_syscall);
	std::vector<uint8_t> tmp(size_t(stride()) * slot_count);
	long rc = impl.erase(key, tmp.data(), from_syscall);
	if (rc == 0)
		std::memcpy(value, tmp.data(), size_t(stride()) * ncpu);
	return rc;
}
template class basic_per_cpu_hash_map_impl<false>;
template class basic_per_cpu_hash_map_impl<true>;

} // namespace bpftime
