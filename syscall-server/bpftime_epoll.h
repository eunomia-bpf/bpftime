/* SPDX-License-Identifier: MIT
 *
 * Minimal non-Linux (macOS/Darwin) compatibility definitions for the Linux
 * epoll and perf_event types referenced by bpftime's cross-platform runtime.
 * Linux builds include the real kernel/glibc headers and never see this file.
 */
#ifndef BPFTIME_EPOLL_H
#define BPFTIME_EPOLL_H

#include <cstddef>
#include <cstdint>
#include <sys/types.h>

#define EPOLLIN 0x001
#define EPOLL_CTL_ADD 1

union epoll_data {
	void *ptr;
	int fd;
	uint32_t u32;
	uint64_t u64;
};

typedef union epoll_data epoll_data_t;

struct epoll_event {
	uint32_t events;
	epoll_data_t data;
};

typedef uint64_t __u64;
typedef uint64_t __aligned_u64;
typedef uint32_t __u32;
typedef uint16_t __u16;
typedef uint8_t __u8;
typedef int16_t __s16;
typedef int32_t __s32;
typedef int64_t __s64;
typedef off_t off64_t;

enum perf_event_type {
	PERF_RECORD_LOST = 2,
	PERF_RECORD_SAMPLE = 9,
};

struct perf_event_header {
	__u32 type;
	__u16 misc;
	__u16 size;
};

/* Exact Linux uapi <linux/perf_event.h> layout for software perf rings. */
struct perf_event_mmap_page {
	__u32 version;
	__u32 compat_version;
	__u32 lock;
	__u32 index;
	__s64 offset;
	__u64 time_enabled;
	__u64 time_running;
	union {
		__u64 capabilities;
		struct {
			__u64 cap_bit0 : 1,
				cap_bit0_is_deprecated : 1,
				cap_user_rdpmc : 1,
				cap_user_time : 1,
				cap_user_time_zero : 1,
				cap_user_time_short : 1,
				cap_____res : 58;
		};
	};
	__u16 pmc_width;
	__u16 time_shift;
	__u32 time_mult;
	__u64 time_offset;
	__u64 time_zero;
	__u32 size;
	__u32 __reserved_1;
	__u64 time_cycles;
	__u64 time_mask;
	__u8 __reserved[116 * 8];
	__u64 data_head;
	__u64 data_tail;
	__u64 data_offset;
	__u64 data_size;
	__u64 aux_head;
	__u64 aux_tail;
	__u64 aux_offset;
	__u64 aux_size;
};

#endif /* BPFTIME_EPOLL_H */
