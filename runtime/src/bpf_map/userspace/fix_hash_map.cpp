/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include <bpf_map/userspace/fix_hash_map.hpp>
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
void *basic_hash_map_impl<Lru>::elem_lookup(const void *key)
{
	void *value = map_impl.elem_lookup(key, Lru);
	if (value == nullptr)
		errno = ENOENT;
	return value;
}

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_update(const void *key,
					   const void *value,
					   uint64_t flags, bool from_syscall)
{
	if (!is_good_update_flag(flags)) {
		errno = EINVAL;
		return -1;
	}
	return map_impl.upsert(key, value, flags, from_syscall, 0,
				_value_size);
}

template <bool Lru>
long basic_hash_map_impl<Lru>::elem_delete(const void *key, bool from_syscall)
{
	return map_impl.erase(key, nullptr, from_syscall);
}

template <bool Lru>
int basic_hash_map_impl<Lru>::lookup_and_delete(const void *key,
						void *value_out,
						bool from_syscall)
{
	if (value_out == nullptr) {
		errno = EINVAL;
		return -1;
	}
	return (int)map_impl.erase(key, value_out, from_syscall);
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
