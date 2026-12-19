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

// Process-local registry of numbers that name bpftime objects without a
// bpftime-reserved OS descriptor behind them (standalone libruntime
// handles and local epoll indices). A set bit must never reach close(2)
// and allocation/dup paths must never let a host descriptor take the
// number.
bool bpftime_handle_slot_is_fd_free(int fd);

// Install the occupancy/claim/release hooks that wire standalone slot
// allocation in libruntime to this registry. Idempotent; safe to call from
// syscall-server startup and from bpftime_epoll_create().
void bpftime_install_handle_slot_hooks();

#endif // BPFTIME_LOCAL_EPOLL_HPP
