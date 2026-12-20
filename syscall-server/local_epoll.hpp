/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_LOCAL_EPOLL_HPP
#define BPFTIME_LOCAL_EPOLL_HPP

#include <signal.h>
#if __linux__
#include <sys/epoll.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif

int bpftime_epoll_create();
int bpftime_epoll_create_at(int fd);
int bpftime_add_ringbuf_fd_to_epoll(int ringbuf_fd, int epoll_fd,
				    epoll_data_t extra_data);
int bpftime_add_software_perf_event_fd_to_epoll(int swpe_fd, int epoll_fd,
						epoll_data_t extra_data);
int bpftime_is_epoll_handler(int fd);
int bpftime_epoll_wait(int fd, struct epoll_event *out_evts, int max_evt,
		       int timeout, const sigset_t *wait_mask = nullptr);
bool bpftime_local_epoll_close(int fd) noexcept;
void bpftime_local_epoll_on_fd_close(int fd);


#endif // BPFTIME_LOCAL_EPOLL_HPP
