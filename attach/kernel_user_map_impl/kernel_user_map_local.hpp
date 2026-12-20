/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_USER_MAP_LOCAL_HPP
#define _BPFTIME_KERNEL_USER_MAP_LOCAL_HPP

#include <unistd.h>

namespace bpftime::detail
{

// Close a process-local fd and mark it invalid. Fds never live in shared
// memory, so every kernel-user map TU closes its own cached handle.
inline void close_local_fd(int &fd) noexcept
{
	if (fd >= 0) {
		close(fd);
		fd = -1;
	}
}

} // namespace bpftime::detail

#endif
