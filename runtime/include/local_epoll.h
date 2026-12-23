// SPDX-License-Identifier: MIT
#pragma once
#include <sys/epoll.h>
#ifdef __cplusplus
extern "C" {
#endif
int bpftime_epoll_create(void);
int bpftime_add_ringbuf_fd_to_epoll(int, int, epoll_data_t);
int bpftime_epoll_wait(int, struct epoll_event *, int, int);
#ifdef __cplusplus
}
#endif
