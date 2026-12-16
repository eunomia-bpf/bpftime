/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include <bpf_map/shared/hash_map_kernel_user.hpp>
#include <unistd.h>

#include <bpf/bpf.h>
#include <bpf/libbpf.h>

namespace bpftime
{

void hash_map_kernel_user_impl::init_map_fd()
{
	map_fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (map_fd < 0) {
		SPDLOG_ERROR("Failed to get fd for kernel map id {}",
			      kernel_map_id);
		return;
	}
	bpf_map_info info = {};
	unsigned int info_len = sizeof(info);
	int res = bpf_obj_get_info_by_fd(map_fd, &info, &info_len);
	if (res < 0) {
		SPDLOG_ERROR("Failed to get info for kernel map id {}",
			      kernel_map_id);
		close(map_fd);
		map_fd = -1;
		return;
	}
	_key_size = info.key_size;
	_value_size = info.value_size;
	// Values above the fixed slot capacity use one per-map buffer, sized
	// once here so the lookup path never allocates.
	if (_value_size > kernel_hash_lookup_scratch::slot_capacity)
		oversized_value.resize(_value_size);
	SPDLOG_DEBUG("create kernel user hash map key size {}, value size {}",
		      _key_size, _value_size);
}

hash_map_kernel_user_impl::hash_map_kernel_user_impl(
	managed_shared_memory &memory, int km_id)
	: oversized_value(1, memory.get_segment_manager()),
	  kernel_map_id(km_id)
{
}

void *hash_map_kernel_user_impl::elem_lookup(const void *key)
{
	SPDLOG_TRACE("Peform elem lookup of hash map");
	if (map_fd < 0) {
		init_map_fd();
		if (map_fd < 0)
			return nullptr;
	}
	if (_value_size == 0)
		return nullptr;
	// Rotating per-thread .bss slot; oversized values use the per-map buffer.
	void *slot = _value_size > kernel_hash_lookup_scratch::slot_capacity
			     ? oversized_value.data()
			     : kernel_hash_lookup_scratch::acquire(_value_size);
	if (slot == nullptr)
		return nullptr;
	if (bpf_map_lookup_elem(map_fd, key, slot) < 0)
		return nullptr;
	return slot;
}

long hash_map_kernel_user_impl::elem_update(const void *key, const void *value,
					    uint64_t flags)
{
	SPDLOG_TRACE("Peform elem update of hash map");
	if (map_fd < 0) {
		init_map_fd();
	}
	SPDLOG_DEBUG("Update shared hash map");
	// Allocate as a local variable to make
	//  it thread safe, since we use sharable lock
	return bpf_map_update_elem(map_fd, key, value, flags);
}

long hash_map_kernel_user_impl::elem_delete(const void *key)
{
	SPDLOG_TRACE("Peform elem delete of hash map");
	if (map_fd < 0) {
		init_map_fd();
	}
	// Allocate as a local variable to make
	//  it thread safe, since we use sharable lock
	return bpf_map_delete_elem(map_fd, key);
}

int hash_map_kernel_user_impl::map_get_next_key(const void *key, void *next_key)
{
	SPDLOG_TRACE("Peform get next key of hash map");
	if (map_fd < 0) {
		init_map_fd();
	}
	// Allocate as a local variable to make
	//  it thread safe, since we use sharable lock
	return bpf_map_get_next_key(map_fd, key, next_key);
}

hash_map_kernel_user_impl::~hash_map_kernel_user_impl()
{
	if (map_fd >= 0) {
		close(map_fd);
	}
}

} // namespace bpftime
