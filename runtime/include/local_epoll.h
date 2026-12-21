// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <sys/epoll.h>
#ifdef __cplusplus
extern "C" {
#endif
int bpftime_epoll_create(void);
int bpftime_epoll_create_at(int);
int bpftime_add_ringbuf_fd_to_epoll(int, int, epoll_data_t);
int bpftime_add_software_perf_event_fd_to_epoll(int, int, epoll_data_t);
int bpftime_is_epoll_handler(int);
int bpftime_epoll_wait(int, struct epoll_event *, int, int);
bool bpftime_local_epoll_close(int);
void bpftime_local_epoll_on_fd_close(int);
#ifdef __cplusplus
}
#endif
