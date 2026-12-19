/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "local_epoll.hpp"
#include "bpftime_shm_internal.hpp"
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <signal.h>
#include <sys/select.h>
#include <type_traits>
#include <unistd.h>

#ifdef __APPLE__
static int sigtimedwait(const sigset_t *set, siginfo_t *info,
			const struct timespec *timeout)
{
	struct timespec start, now;
	clock_gettime(CLOCK_REALTIME, &start);
	int sig;
	while (true) {
		if (sigwait(set, &sig) == 0) {
			if (info != nullptr) {
				std::memset(info, 0, sizeof(*info));
				info->si_signo = sig;
			}
			return sig;
		}
		clock_gettime(CLOCK_REALTIME, &now);
		if ((now.tv_sec - start.tv_sec) > timeout->tv_sec ||
		    ((now.tv_sec - start.tv_sec) == timeout->tv_sec &&
		     (now.tv_nsec - start.tv_nsec) > timeout->tv_nsec)) {
			errno = EAGAIN;
			return -1;
		}
		usleep(1000);
	}
}
#endif

namespace
{
using namespace bpftime;

constexpr size_t MAX_LOCAL_EPOLL_INSTANCES = 64;
constexpr size_t MAX_LOCAL_EPOLL_ENTRIES = 1024;

struct local_epoll_entry {
	int epfd;
	int fd;
	bool is_ringbuf;
	epoll_data_t data;
};

struct local_epoll_table {
	uint64_t bound_gen;
	int epfds[MAX_LOCAL_EPOLL_INSTANCES];
	size_t epfd_count;
	local_epoll_entry entries[MAX_LOCAL_EPOLL_ENTRIES];
	size_t entry_count;
};
static_assert(std::is_trivially_destructible_v<local_epoll_table>);

local_epoll_table g_local_epoll{};

void sync_session(const bpftime_shm &shm) noexcept
{
	const uint64_t gen = shm.local_generation();
	if (gen == 0 || gen != g_local_epoll.bound_gen) {
		g_local_epoll.epfd_count = 0;
		g_local_epoll.entry_count = 0;
		g_local_epoll.bound_gen = gen;
	}
}

ssize_t find_epfd(int fd) noexcept
{
	for (size_t i = 0; i < g_local_epoll.epfd_count; ++i)
		if (g_local_epoll.epfds[i] == fd)
			return static_cast<ssize_t>(i);
	return -1;
}

int add_entry(int epfd, int fd, bool is_ringbuf, epoll_data_t data) noexcept
{
	if (!bpftime_is_epoll_handler(epfd)) {
		errno = EINVAL;
		return -1;
	}
	if (g_local_epoll.entry_count >= MAX_LOCAL_EPOLL_ENTRIES) {
		errno = ENOSPC;
		return -1;
	}
	g_local_epoll.entries[g_local_epoll.entry_count++] = {
		epfd, fd, is_ringbuf, data
	};
	return 0;
}

int find_ringbuf_alias(const bpftime_shm &shm, int exclude_fd,
		       ringbuf_map_impl *impl) noexcept
{
	const auto *mgr = shm.get_manager();
	const size_t n = mgr ? mgr->size() : 0;
	for (size_t j = 0; j < n; ++j) {
		const int cand = static_cast<int>(j);
		if (cand != exclude_fd && shm.is_ringbuf_map_fd(cand) &&
		    shm.try_get_ringbuf_map_impl(cand).value_or(nullptr) ==
			    impl)
			return cand;
	}
	return -1;
}
} // namespace

int bpftime_epoll_create_at(int fd)
{
	auto &shm = shm_holder.global_shared_memory;
	sync_session(shm);
	const auto *mgr = shm.get_manager();
	if (fd < 0 || mgr == nullptr ||
	    static_cast<size_t>(fd) >= mgr->size()) {
		errno = EINVAL;
		return -1;
	}
	if (mgr->is_allocated(fd) || find_epfd(fd) >= 0) {
		errno = EEXIST;
		return -1;
	}
	if (g_local_epoll.epfd_count >= MAX_LOCAL_EPOLL_INSTANCES) {
		errno = ENOSPC;
		return -1;
	}
	g_local_epoll.epfds[g_local_epoll.epfd_count++] = fd;
	return fd;
}

int bpftime_epoll_create()
{
	auto &shm = shm_holder.global_shared_memory;
	sync_session(shm);
	const auto *mgr = shm.get_manager();
	if (mgr == nullptr) {
		errno = EINVAL;
		return -1;
	}
	// Teach standalone shm slot allocation about epoll-reserved indices
	// so a later bpftime_*_create(-1, ...) cannot pick the same number.
	// Before the first epoll exists every lookup misses anyway.
	bpftime::set_external_slot_occupancy_hook([](int fd) {
		return find_epfd(fd) >= 0;
	});
	// A local epoll only needs a unique shared-memory index; it never
	// opens an OS fd. Scan from the high end downward so the index
	// cannot collide with a kernel-allocated descriptor (the kernel
	// hands out low fds), and skip slots 0..2, installed handlers and
	// indices already taken by other epoll instances.
	for (size_t i = mgr->size(); i-- > 3;) {
		int fd = static_cast<int>(i);
		if (!mgr->is_allocated(fd) && find_epfd(fd) < 0)
			return bpftime_epoll_create_at(fd);
	}
	errno = ENOSPC;
	return -1;
}

int bpftime_is_epoll_handler(int fd)
{
	if (fd < 0)
		return 0;
	auto &shm = shm_holder.global_shared_memory;
	sync_session(shm);
	if (g_local_epoll.epfd_count == 0 || find_epfd(fd) < 0)
		return 0;
	const auto *mgr = shm.get_manager();
	return (mgr != nullptr && mgr->is_allocated(fd)) ? 0 : 1;
}

int bpftime_add_ringbuf_fd_to_epoll(int ringbuf_fd, int epoll_fd,
				    epoll_data_t extra_data)
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.try_get_ringbuf_map_impl(ringbuf_fd).value_or(nullptr)) {
		errno = EINVAL;
		return -1;
	}
	return add_entry(epoll_fd, ringbuf_fd, true, extra_data);
}

int bpftime_add_software_perf_event_fd_to_epoll(int swpe_fd, int epoll_fd,
						epoll_data_t extra_data)
{
	if (!shm_holder.global_shared_memory.try_get_software_perf_data(
		    swpe_fd)) {
		errno = EINVAL;
		return -1;
	}
	return add_entry(epoll_fd, swpe_fd, false, extra_data);
}

void bpftime_local_epoll_on_fd_close(int fd)
{
	if (fd < 0)
		return;
	auto &shm = shm_holder.global_shared_memory;
	sync_session(shm);
	if (g_local_epoll.epfd_count == 0)
		return;
	if (ssize_t idx = find_epfd(fd); idx >= 0) {
		g_local_epoll.epfds[idx] =
			g_local_epoll.epfds[--g_local_epoll.epfd_count];
		for (size_t i = 0; i < g_local_epoll.entry_count;) {
			if (g_local_epoll.entries[i].epfd == fd)
				g_local_epoll.entries[i] =
					g_local_epoll.entries
						[--g_local_epoll.entry_count];
			else
				++i;
		}
		if (g_local_epoll.epfd_count == 0)
			return;
	}
	if (g_local_epoll.entry_count == 0)
		return;
	const bool is_rb = shm.is_ringbuf_map_fd(fd);
	if (!is_rb && !shm.is_software_perf_event_handler_fd(fd))
		return;
	int alias = -1;
	bool searched = false;
	ringbuf_map_impl *impl =
		is_rb ? shm.try_get_ringbuf_map_impl(fd).value_or(nullptr) :
			nullptr;
	for (size_t i = 0; i < g_local_epoll.entry_count;) {
		auto &e = g_local_epoll.entries[i];
		if (e.fd != fd) {
			++i;
			continue;
		}
		if (e.is_ringbuf && impl != nullptr) {
			if (!searched) {
				searched = true;
				alias = find_ringbuf_alias(shm, fd, impl);
			}
			if (alias >= 0) {
				e.fd = alias;
				++i;
				continue;
			}
		}
		g_local_epoll.entries[i] =
			g_local_epoll.entries[--g_local_epoll.entry_count];
	}
}

int bpftime_epoll_wait(int fd, struct epoll_event *out_evts, int max_evt,
		       int timeout)
{
	if (timeout < -1 || !bpftime_is_epoll_handler(fd)) {
		errno = EINVAL;
		return -1;
	}
	auto &shm = shm_holder.global_shared_memory;
	using namespace std::chrono;
	auto start_time = high_resolution_clock::now();
	int next_id = 0;
	sigset_t orig_sigset, to_block;
	sigemptyset(&to_block);
	sigaddset(&to_block, SIGINT);
	sigaddset(&to_block, SIGTERM);
	if (sigprocmask(SIG_BLOCK, &to_block, &orig_sigset) == -1) {
		errno = EINVAL;
		return -1;
	}
	timespec ts{ .tv_sec = 0, .tv_nsec = 1000 * 1000 };
	bool failed_with_intr = false;
	while (next_id < max_evt) {
		auto elapsed = duration_cast<milliseconds>(
			high_resolution_clock::now() - start_time);
		if (timeout > 0 && elapsed.count() > timeout)
			break;
		// Poll pending blocked signals so ready sources cannot starve SIGINT/SIGTERM.
		sigset_t pending_now;
		if (sigpending(&pending_now) == 0 &&
		    (sigismember(&pending_now, SIGINT) ||
		     sigismember(&pending_now, SIGTERM))) {
			siginfo_t sig_info;
			const timespec nonblock{ .tv_sec = 0, .tv_nsec = 0 };
			if (int sig = sigtimedwait(&to_block, &sig_info,
						   &nonblock);
			    sig > 0) {
				struct sigaction act;
				sigaction(sig, nullptr, &act);
				if ((act.sa_flags & SA_SIGINFO) &&
				    act.sa_sigaction)
					act.sa_sigaction(sig, &sig_info,
							 nullptr);
				else if (auto f = act.sa_handler)
					f(sig);
				failed_with_intr = true;
				break;
			}
		}
		for (size_t i = 0;
		     i < g_local_epoll.entry_count && next_id < max_evt; ++i) {
			const auto &p = g_local_epoll.entries[i];
			if (p.epfd != fd)
				continue;
			bool ready = false;
			if (p.is_ringbuf) {
				if (auto impl = shm.try_get_ringbuf_map_impl(
					    p.fd);
				    impl.value_or(nullptr) != nullptr)
					ready = impl.value()->has_data();
			} else if (auto *sw =
					   shm.try_get_software_perf_data(p.fd))
				ready = sw->has_data();
			if (ready)
				out_evts[next_id++] = { .events = EPOLLIN,
							.data = p.data };
		}
		if (next_id > 0 || timeout == 0)
			break;
		if (pselect(0, nullptr, nullptr, nullptr, &ts, &orig_sigset) ==
			    -1 &&
		    errno == EINTR) {
			failed_with_intr = true;
			break;
		}
	}
	sigprocmask(SIG_SETMASK, &orig_sigset, nullptr);
	if (failed_with_intr) {
		errno = EINTR;
		return -1;
	}
	return next_id;
}
