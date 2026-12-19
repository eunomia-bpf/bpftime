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
#include <fcntl.h>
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

// Numbers that name bpftime objects which never reserved an OS
// descriptor: standalone libruntime handler slots (claimed through the
// runtime hooks) and local epoll indices created by bpftime_epoll_create().
// A set bit must never be passed to close(2), and allocation/dup paths
// must never let a host descriptor take the same number. Process-local
// .bss state; reset together with the epoll session on an shm generation
// change.
struct fd_free_handle_registry {
	std::atomic<uint64_t> word[MAX_MAX_FD_COUNT / 64]{};

	bool claim(int fd) noexcept
	{
		if (fd < 3 || static_cast<size_t>(fd) >= MAX_MAX_FD_COUNT)
			return false;
		const uint64_t bit = uint64_t{ 1 } << (fd & 63);
		return (word[fd >> 6].fetch_or(bit,
					       std::memory_order_acq_rel) &
			bit) == 0;
	}

	void release(int fd) noexcept
	{
		if (fd < 0 || static_cast<size_t>(fd) >= MAX_MAX_FD_COUNT)
			return;
		const uint64_t bit = uint64_t{ 1 } << (fd & 63);
		word[fd >> 6].fetch_and(~bit, std::memory_order_acq_rel);
	}

	bool test(int fd) const noexcept
	{
		if (fd < 0 || static_cast<size_t>(fd) >= MAX_MAX_FD_COUNT)
			return false;
		const uint64_t bit = uint64_t{ 1 } << (fd & 63);
		return (word[fd >> 6].load(std::memory_order_acquire) &
			bit) != 0;
	}

	void reset() noexcept
	{
		for (auto &w : word)
			w.store(0, std::memory_order_release);
	}
};
fd_free_handle_registry g_fd_free_handles;

void sync_session(const bpftime_shm &shm) noexcept
{
	const uint64_t gen = shm.local_generation();
	if (gen == 0 || gen != g_local_epoll.bound_gen) {
		g_local_epoll.epfd_count = 0;
		g_local_epoll.entry_count = 0;
		g_local_epoll.bound_gen = gen;
		g_fd_free_handles.reset();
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
	// Wire standalone shm slot allocation to the fd-free registry so a
	// later bpftime_*_create(-1, ...) cannot pick an epoll index, an
	// existing fd-free handle or a number naming a live OS descriptor.
	bpftime_install_handle_slot_hooks();
	// A local epoll only needs a unique shared-memory index; it never
	// opens an OS fd. Scan from the high end downward over slots that
	// are free in the handler table, unused by another epoll, free in
	// the OS fd table (fcntl(F_GETFD) fails on a number with no
	// descriptor) and unclaimed by the fd-free registry. A high slot is
	// not inherently safe: fcntl(F_DUPFD_CLOEXEC, min) can place a host
	// descriptor on any free number >= min, including the top slot.
	for (size_t i = mgr->size(); i-- > 3;) {
		int fd = static_cast<int>(i);
		if (mgr->is_allocated(fd) || find_epfd(fd) >= 0 ||
		    ::fcntl(fd, F_GETFD) >= 0 ||
		    !g_fd_free_handles.claim(fd))
			continue;
		if (bpftime_epoll_create_at(fd) >= 0)
			return fd;
		g_fd_free_handles.release(fd);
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

bool bpftime_handle_slot_is_fd_free(int fd)
{
	return g_fd_free_handles.test(fd);
}

void bpftime_install_handle_slot_hooks()
{
	// Occupancy: standalone allocation rejects epoll indices, registered
	// fd-free handles and numbers that currently name a live OS
	// descriptor, so an fd-free handle can never share a number with an
	// open host descriptor.
	bpftime::set_external_slot_occupancy_hook([](int fd) {
		return find_epfd(fd) >= 0 || g_fd_free_handles.test(fd) ||
		       ::fcntl(fd, F_GETFD) >= 0;
	});
	bpftime::set_external_slot_claim_hook(
		[](int fd) { (void)g_fd_free_handles.claim(fd); });
	bpftime::set_external_slot_release_hook(
		[](int fd) { g_fd_free_handles.release(fd); });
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
	// A standalone epoll index (bpftime_epoll_create) is an fd-free
	// handle; a kernel epoll registered through bpftime_epoll_create_at
	// was never claimed, so this is a no-op for it.
	g_fd_free_handles.release(fd);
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
