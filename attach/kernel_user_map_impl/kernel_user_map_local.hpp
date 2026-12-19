/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_USER_MAP_LOCAL_HPP
#define _BPFTIME_KERNEL_USER_MAP_LOCAL_HPP

#include "bpftime_shm_safe.hpp"
#include "spdlog/spdlog.h"
#include <bpf/bpf.h>
#include <unistd.h>

namespace bpftime::detail
{

inline int open_kernel_map_fd(int kernel_map_id) noexcept
{
	const int fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (fd < 0)
		SPDLOG_ERROR("Failed to get fd for kernel map id {}: {}",
			     kernel_map_id, fd);
	return fd;
}

inline bool probe_kernel_map_info(int kernel_map_id,
				  bpf_map_info &info) noexcept
{
	if (kernel_map_id <= 0)
		return false;
	const int fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (fd < 0)
		return false;
	unsigned int len = sizeof(info);
	const int rc = bpf_obj_get_info_by_fd(fd, &info, &len);
	close(fd);
	return rc == 0;
}

inline void close_local_fd(int &fd) noexcept
{
	if (fd >= 0) {
		close(fd);
		fd = -1;
	}
}

constinit inline process_local_slot_table<int> g_kernel_map_fd_table{};

inline int resolve_kernel_map_fd(shm_map_slot slot, int kernel_map_id) noexcept
{
	int err = 0;
	const int *fdp = g_kernel_map_fd_table.get_or_init(
		slot, static_cast<uint32_t>(kernel_map_id),
		[kernel_map_id](int &out) noexcept -> int {
			const int fd = open_kernel_map_fd(kernel_map_id);
			if (fd < 0)
				return fd;
			out = fd;
			return 0;
		},
		&err);
	return fdp ? *fdp : (err ? err : -EPERM);
}

inline void evict_kernel_map_fd(shm_map_slot slot) noexcept
{
	g_kernel_map_fd_table.evict(slot, close_local_fd);
}

} // namespace bpftime::detail

#endif
