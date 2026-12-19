/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_LOCAL_EPOLL_HPP
#define BPFTIME_LOCAL_EPOLL_HPP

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
		       int timeout);
void bpftime_local_epoll_on_fd_close(int fd);

// Numbers naming bpftime objects with no reserved OS descriptor. A set
// bit never reaches close(2) and allocation/dup paths never let a host
// descriptor take the number.
bool bpftime_handle_slot_is_fd_free(int fd);

// Idempotent occupancy/claim/release hooks for standalone slot allocation.
void bpftime_install_handle_slot_hooks();

#endif // BPFTIME_LOCAL_EPOLL_HPP
