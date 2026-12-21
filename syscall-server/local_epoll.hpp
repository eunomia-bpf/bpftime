/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_LOCAL_EPOLL_HPP
#define BPFTIME_LOCAL_EPOLL_HPP

#include <pthread.h>
#include <signal.h>
#if __linux__
#include <sys/epoll.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif

// Block between polls and let pselect atomically restore the caller's mask
// while sleeping, so a stop signal during a readiness scan still yields EINTR.
class epoll_stop_signal_block {
    public:
	explicit epoll_stop_signal_block(bool block)
	{
		if (!block)
			return;
		sigset_t stop;
		sigemptyset(&stop);
		sigaddset(&stop, SIGINT);
		sigaddset(&stop, SIGTERM);
		active = pthread_sigmask(SIG_BLOCK, &stop, &host_mask) == 0;
	}
	~epoll_stop_signal_block()
	{
		if (active)
			pthread_sigmask(SIG_SETMASK, &host_mask, nullptr);
	}
	const sigset_t *wait_mask() const
	{
		return active ? &host_mask : nullptr;
	}

    private:
	bool active = false;
	sigset_t host_mask;
};

extern "C" {
int bpftime_epoll_create();
int bpftime_epoll_create_at(int fd);
int bpftime_add_ringbuf_fd_to_epoll(int ringbuf_fd, int epoll_fd,
				    epoll_data_t extra_data);
int bpftime_add_software_perf_event_fd_to_epoll(int swpe_fd, int epoll_fd,
						epoll_data_t extra_data);
int bpftime_is_epoll_handler(int fd);
int bpftime_wait_masked(int, epoll_event *, int, int, const sigset_t *);
bool bpftime_local_epoll_close(int fd) noexcept;
void bpftime_local_epoll_on_fd_close(int fd);
}

inline int bpftime_epoll_wait(int fd, epoll_event *out, int max, int timeout,
			      const sigset_t *mask = nullptr)
{
	epoll_stop_signal_block guard(timeout != 0 && !mask);
	return bpftime_wait_masked(fd, out, max, timeout,
				   mask ? mask : guard.wait_mask());
}
#endif
