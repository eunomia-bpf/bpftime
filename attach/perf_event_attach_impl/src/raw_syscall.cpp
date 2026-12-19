/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "raw_syscall.hpp"
#include <cerrno>

namespace bpftime
{
#if defined(__linux__) && defined(__x86_64__)
int64_t raw_syscall(int64_t nr, int64_t a0, int64_t a1, int64_t a2, int64_t a3,
		    int64_t a4, int64_t a5) noexcept
{
	int64_t ret;
	register int64_t r10 __asm__("r10") = a3;
	register int64_t r8 __asm__("r8") = a4;
	register int64_t r9 __asm__("r9") = a5;
	__asm__ volatile("syscall"
			 : "=a"(ret)
			 : "a"(nr), "D"(a0), "S"(a1), "d"(a2), "r"(r10),
			   "r"(r8), "r"(r9)
			 : "rcx", "r11", "memory", "cc");
	return ret;
}
#elif defined(__linux__) && defined(__aarch64__)
int64_t raw_syscall(int64_t nr, int64_t a0, int64_t a1, int64_t a2, int64_t a3,
		    int64_t a4, int64_t a5) noexcept
{
	register int64_t x8 __asm__("x8") = nr;
	register int64_t x0 __asm__("x0") = a0;
	register int64_t x1 __asm__("x1") = a1;
	register int64_t x2 __asm__("x2") = a2;
	register int64_t x3 __asm__("x3") = a3;
	register int64_t x4 __asm__("x4") = a4;
	register int64_t x5 __asm__("x5") = a5;
	__asm__ volatile("svc #0"
			 : "=r"(x0)
			 : "r"(x8), "0"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x4),
			   "r"(x5)
			 : "memory", "cc");
	return x0;
}
#else
int64_t raw_syscall(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
		    int64_t) noexcept
{
	return -ENOSYS;
}
#endif
} // namespace bpftime
