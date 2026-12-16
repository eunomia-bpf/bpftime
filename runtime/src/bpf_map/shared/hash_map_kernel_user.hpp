/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_HASH_MAP_HPP
#define _BPFTIME_KERNEL_HASH_MAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/vector.hpp>
#include <bpf_map/map_common_def.hpp>
namespace bpftime
{

using namespace boost::interprocess;

// Per-thread .bss scratch for kernel hash syscall lookups.
struct kernel_hash_lookup_tag {};
using kernel_hash_lookup_scratch =
	bpf_lookup_scratch_pool<kernel_hash_lookup_tag>;

// implementation of hash map
class hash_map_kernel_user_impl {

	uint32_t _key_size;
	uint32_t _value_size;

	// Per-map exact-size buffer for values larger than slot_capacity.
	bytes_vec oversized_value;

	int kernel_map_id = -1;
	int map_fd = -1;

	void init_map_fd();

    public:
	const static bool should_lock = false;
	hash_map_kernel_user_impl(managed_shared_memory &memory, int km_id);
	~hash_map_kernel_user_impl();

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);
};
} // namespace bpftime

#endif // _BPFTIME_KERNEL_HASH_MAP_HPP
