// SPDX-License-Identifier: MIT
#pragma once
#include <linux/filter.h>
#include <linux/types.h>

// Detect whether the libc filter header exposed the classic BPF structures.
// BPF_STMT is the reliable sentinel across glibc/musl/bionic variants.
#if !defined(BPF_STMT)

struct sock_filter {
	__u16 code;
	__u8 jt;
	__u8 jf;
	__u32 k;
};

struct sock_fprog {
	unsigned short len;
	struct sock_filter *filter;
};

#define BPF_STMT(code, k)                                                     \
	{                                                                     \
		(unsigned short)(code), 0, 0, k                                  \
	}
#define BPF_JUMP(code, k, jt, jf)                                            \
	{                                                                     \
		(unsigned short)(code), (unsigned char)(jt),                      \
			(unsigned char)(jf), k                                       \
	}
#endif // !BPF_STMT
