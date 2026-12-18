/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_map/shared/kernel_user_map_local.hpp>
#include <bpf_map/shared/percpu_array_map_kernel_user.hpp>
#include "platform_utils.hpp"
#include <bpf/bpf.h>
#include <bpf/libbpf.h>

namespace bpftime
{

static size_t percpu_stride(uint32_t value_size) noexcept
{
	return (static_cast<size_t>(value_size) + 7u) & ~static_cast<size_t>(7u);
}

void *percpu_array_map_kernel_user_impl::elem_lookup(const void *key)
{
	if (_value_size == 0 || ncpu <= 0 ||
	    value_data.size() <
		    percpu_stride(_value_size) * static_cast<size_t>(ncpu))
		return nullptr;
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	if (fd < 0 || bpf_map_lookup_elem(fd, key, value_data.data()) < 0)
		return nullptr;
	return value_data.data();
}

long percpu_array_map_kernel_user_impl::elem_update(const void *key,
						    const void *value,
						    uint64_t flags)
{
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	return fd < 0 ? fd : bpf_map_update_elem(fd, key, value, flags);
}

long percpu_array_map_kernel_user_impl::elem_delete(const void *key)
{
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	return fd < 0 ? fd : bpf_map_delete_elem(fd, key);
}

int percpu_array_map_kernel_user_impl::map_get_next_key(const void *key,
							void *next_key)
{
	const int fd = detail::resolve_kernel_map_fd(local_slot_, kernel_map_id);
	return fd < 0 ? fd : bpf_map_get_next_key(fd, key, next_key);
}

percpu_array_map_kernel_user_impl::percpu_array_map_kernel_user_impl(
	const shm_init_ctx &ctx, shm_map_slot local_slot, int kernel_map_id)
	: kernel_map_id(kernel_map_id), local_slot_(local_slot),
	  value_data(1, ctx.segment_manager())
{
	// The kernel writes a value for every possible CPU, which libbpf reads
	// from /sys/devices/system/cpu/possible; sysconf may count fewer.
	const int n = libbpf_num_possible_cpus();
	ncpu = n > 0 ? n : bpftime_possible_cpus();
	bpf_map_info info{};
	if (detail::probe_kernel_map_info(kernel_map_id, info)) {
		_value_size = info.value_size;
		if (_value_size > 0 && ncpu > 0)
			value_data.resize(percpu_stride(_value_size) *
					  static_cast<size_t>(ncpu));
	}
}

percpu_array_map_kernel_user_impl::~percpu_array_map_kernel_user_impl()
{
	detail::evict_kernel_map_fd(local_slot_);
}

} // namespace bpftime
