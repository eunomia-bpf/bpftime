/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_PERF_EVENT_ATTACH_RAW_SYSCALL_HPP
#define BPFTIME_PERF_EVENT_ATTACH_RAW_SYSCALL_HPP

#include <cstdint>

namespace bpftime
{
// Native Linux syscall ABI via inline asm so no interposed libc symbol is
// entered. Non x86_64/aarch64 returns -ENOSYS. External so tests can seam it.
int64_t raw_syscall(int64_t nr, int64_t a0 = 0, int64_t a1 = 0, int64_t a2 = 0,
		    int64_t a3 = 0, int64_t a4 = 0, int64_t a5 = 0) noexcept;
} // namespace bpftime

#endif
