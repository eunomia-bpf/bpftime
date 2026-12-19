/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include <bpf_map/shared/hash_map_kernel_user.hpp>
#include <bpf_map/shared/kernel_user_map_local.hpp>
#include <bpf/bpf.h>

namespace bpftime
{

hash_map_kernel_user_impl::hash_map_kernel_user_impl(
	const shm_init_ctx &ctx, shm_map_slot local_slot, int km_id)
	: value_vec(1, ctx.segment_manager()), kernel_map_id(km_id),
	  local_slot_(local_slot)
{
	bpf_map_info info{};
	if (detail::probe_kernel_map_info(kernel_map_id, info)) {
		_value_size = info.value_size;
		if (_value_size > 0)
			value_vec.resize(_value_size);
		SPDLOG_DEBUG(
			"create kernel user hash map key size {}, value size {}",
			info.key_size, _value_size);
	}
}

void *hash_map_kernel_user_impl::elem_lookup(const void *key)
{
	SPDLOG_TRACE("Peform elem lookup of hash map");
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	if (fd < 0 || _value_size == 0 || value_vec.size() < _value_size)
		return nullptr;
	return bpf_map_lookup_elem(fd, key, value_vec.data()) < 0 ?
		       nullptr :
		       value_vec.data();
}

long hash_map_kernel_user_impl::elem_update(const void *key, const void *value,
					    uint64_t flags)
{
	SPDLOG_TRACE("Peform elem update of hash map");
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	if (fd < 0)
		return fd;
	SPDLOG_DEBUG("Update shared hash map");
	return bpf_map_update_elem(fd, key, value, flags);
}

long hash_map_kernel_user_impl::elem_delete(const void *key)
{
	SPDLOG_TRACE("Peform elem delete of hash map");
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	return fd < 0 ? fd : bpf_map_delete_elem(fd, key);
}

int hash_map_kernel_user_impl::map_get_next_key(const void *key, void *next_key)
{
	SPDLOG_TRACE("Peform get next key of hash map");
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	return fd < 0 ? fd : bpf_map_get_next_key(fd, key, next_key);
}

hash_map_kernel_user_impl::~hash_map_kernel_user_impl()
{
	detail::evict_kernel_map_fd(local_slot_);
}

} // namespace bpftime
