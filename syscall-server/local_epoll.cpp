/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "local_epoll.hpp"
#include "bpftime_shm_internal.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <sys/select.h>
#include <unistd.h>

namespace
{
using namespace bpftime;

constexpr size_t MAX_LOCAL_EPOLL_INSTANCES = 64;
constexpr size_t MAX_LOCAL_EPOLL_ENTRIES = 1024;

// Compare the descriptor and its incarnation in one operation. Closing an
// instance invalidates all of its registrations, even an interrupted ADD.
// No reader waits for a writer, including in a signal handler or fork child.
struct descriptor {
	int fd;
	uint32_t generation;
	bool operator==(const descriptor &) const = default;
};
struct epoll_id {
	int index;
	uint32_t generation;
	bool operator==(const epoll_id &) const = default;
};
constexpr int vacant = -1;
constexpr uint32_t publishing = 1u << 31;
struct instance {
	std::atomic<descriptor> id{ descriptor{ vacant, 0 } };
	std::atomic<uint64_t> session{};
};
struct registration {
	std::atomic<descriptor> source{ descriptor{ vacant, 0 } };
	std::atomic<epoll_id> owner{};
	std::atomic<epoll_data_t> data{};
};
static_assert(std::atomic<epoll_id>::is_always_lock_free);
static_assert(std::atomic<descriptor>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<epoll_data_t>::is_always_lock_free);
constinit instance instances[MAX_LOCAL_EPOLL_INSTANCES];
constinit registration entries[MAX_LOCAL_EPOLL_ENTRIES];

epoll_id find_epfd(int fd) noexcept
{
	const auto &shm = shm_holder.global_shared_memory;
	const auto session = shm.local_generation();
	if (fd < 0 || session == 0)
		return { vacant, 0 };
	for (size_t i = 0; i < MAX_LOCAL_EPOLL_INSTANCES; ++i) {
		const auto &slot = instances[i];
		auto id = slot.id.load(std::memory_order_acquire);
		if (id.fd == fd &&
		    slot.session.load(std::memory_order_acquire) == session &&
		    !shm.is_exist_fake_fd(fd))
			return { static_cast<int>(i), id.generation };
	}
	return { vacant, 0 };
}

bool live(epoll_id owner) noexcept
{
	const auto &slot = instances[owner.index];
	const auto id = slot.id.load(std::memory_order_acquire);
	return id.fd != vacant && id.generation == owner.generation &&
	       slot.session.load(std::memory_order_acquire) ==
		       shm_holder.global_shared_memory.local_generation();
}

int add_entry(int epfd, int fd, bool is_ringbuf, epoll_data_t data) noexcept
{
	const auto owner = find_epfd(epfd);
	if (owner.index == vacant)
		return errno = EINVAL, -1;
	// Keep the source visible to close while publishing the payload.
	// Skip an interrupted writer. After fork, only the parent's unfinished
	// writes can be reclaimed, identified by their different pid.
	const descriptor claim{ fd,
				publishing | static_cast<uint32_t>(getpid()) };
	for (auto &e : entries) {
		auto old = e.source.load(std::memory_order_acquire);
		if (old.generation & publishing) {
			if (old.generation == claim.generation)
				continue;
		} else if (old.fd >= 0 &&
			   live(e.owner.load(std::memory_order_acquire))) {
			continue;
		}
		if (!e.source.compare_exchange_strong(old, claim))
			continue;
		const auto gen = (old.generation + 1) & ~publishing;
		const auto &shm = shm_holder.global_shared_memory;
		const bool valid =
			is_ringbuf ?
				shm.try_get_ringbuf_map_impl(fd) != nullptr :
				shm.try_get_software_perf_data(fd) != nullptr;
		e.owner.store(owner, std::memory_order_release);
		e.data.store(data, std::memory_order_release);
		auto expected = claim;
		if (valid && live(owner) &&
		    e.source.compare_exchange_strong(expected, { fd, gen }))
			return 0;
		// A cancelled claim stays private until this writer retires it.
		e.source.store({ vacant, gen }, std::memory_order_release);
		return errno = EBADF, -1;
	}
	return errno = ENOSPC, -1;
}

int find_ringbuf_alias(const bpftime_shm &shm, int exclude_fd,
		       ringbuf_map_impl *impl) noexcept
{
	const auto *mgr = shm.get_manager();
	const size_t n = mgr ? mgr->size() : 0;
	for (size_t j = 0; j < n; ++j) {
		const int cand = static_cast<int>(j);
		if (cand != exclude_fd &&
		    shm.try_get_ringbuf_map_impl(cand) == impl)
			return cand;
	}
	return -1;
}
} // namespace

int bpftime_epoll_create_at(int fd)
{
	auto &shm = shm_holder.global_shared_memory;
	const auto *mgr = shm.get_manager();
	const auto session = shm.local_generation();
	if (fd < 0 || !mgr || static_cast<size_t>(fd) >= mgr->size() ||
	    !session)
		return errno = EINVAL, -1;
	if (shm.is_exist_fake_fd(fd) || find_epfd(fd).index != vacant)
		return errno = EEXIST, -1;
	for (auto &slot : instances) {
		auto old = slot.id.load(std::memory_order_acquire);
		if (slot.session.load(std::memory_order_acquire) != session) {
			if (!slot.id.compare_exchange_strong(
				    old, { vacant, old.generation }))
				continue;
			slot.session.store(session, std::memory_order_release);
			old.fd = vacant;
		}
		if (old.fd == vacant &&
		    slot.id.compare_exchange_strong(old,
						    { fd, old.generation + 1 }))
			return fd;
	}
	return errno = ENOSPC, -1;
}

int bpftime_epoll_create()
{
	auto &shm = shm_holder.global_shared_memory;
	// Syscall-server mode: allocate_unused_slot() reserves a real
	// /dev/null descriptor through the handle fd hooks. Standalone: a
	// pure high-end shared-memory index; the allocator skips live epoll
	// numbers through its optional epoll predicate.
	int fd = shm.allocate_unused_slot();
	if (fd < 0) {
		errno = fd == -ENOSPC ? ENOSPC : EINVAL;
		return -1;
	}
	if (bpftime_epoll_create_at(fd) < 0) {
		shm.release_unused_slot(fd);
		errno = ENOSPC;
		return -1;
	}
	return fd;
}

int bpftime_is_epoll_handler(int fd)
{
	return find_epfd(fd).index != vacant;
}

int bpftime_add_ringbuf_fd_to_epoll(int ringbuf_fd, int epoll_fd,
				    epoll_data_t extra_data)
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.try_get_ringbuf_map_impl(ringbuf_fd)) {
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

bool bpftime_local_epoll_close(int fd) noexcept
{
	const auto owner = find_epfd(fd);
	if (owner.index == vacant)
		return false;
	descriptor expected{ fd, owner.generation };
	return instances[owner.index].id.compare_exchange_strong(
		expected, { vacant, owner.generation });
}

void bpftime_local_epoll_on_fd_close(int fd)
{
	if (fd < 0 || bpftime_local_epoll_close(fd))
		return;
	auto &shm = shm_holder.global_shared_memory;
	int alias = vacant;
	bool searched = false;
	for (auto &e : entries) {
		auto old = e.source.load(std::memory_order_acquire);
		if (old.fd != fd)
			continue;
		if (old.generation & publishing) {
			if (e.source.compare_exchange_strong(
				    old, { vacant, old.generation }) ||
			    old.fd != fd)
				continue;
		}
		if (!searched) {
			if (auto *impl = shm.try_get_ringbuf_map_impl(fd))
				alias = find_ringbuf_alias(shm, fd, impl);
			searched = true;
		}
		e.source.compare_exchange_strong(
			old, { alias, (old.generation + 1) & ~publishing });
	}
}

int bpftime_epoll_wait(int fd, struct epoll_event *out_evts, int max_evt,
		       int timeout, const sigset_t *wait_mask)
{
	if (timeout < -1 || max_evt <= 0) {
		errno = EINVAL;
		return -1;
	}
	auto &shm = shm_holder.global_shared_memory;
	using namespace std::chrono;
	auto start_time = steady_clock::now();
	const auto owner = find_epfd(fd);
	if (owner.index == vacant)
		return errno = EBADF, -1;
	int next_id = 0;
	const timespec ts{ .tv_sec = 0, .tv_nsec = 1000 * 1000 };
	while (next_id < max_evt) {
		auto elapsed = duration_cast<milliseconds>(steady_clock::now() -
							   start_time);
		if (timeout > 0 && elapsed.count() >= timeout)
			break;
		if (!live(owner))
			return errno = EBADF, -1;
		for (const auto &e : entries) {
			auto source = e.source.load(std::memory_order_acquire);
			if (source.fd < 0 || (source.generation & publishing) ||
			    e.owner.load(std::memory_order_acquire) != owner)
				continue;
			auto data = e.data.load(std::memory_order_acquire);
			bool ready = false;
			if (auto *r = shm.try_get_ringbuf_map_impl(source.fd))
				ready = bpftime_rs_ringbuf_has_data(
						r->data.get(),
						r->consumer_pos.get(),
						r->producer_pos.get(),
						r->max_ent) != 0;
			else if (auto *sw = shm.try_get_software_perf_data(
					 source.fd))
				ready = sw->has_data();
			if (ready &&
			    e.source.load(std::memory_order_acquire) ==
				    source &&
			    live(owner)) {
				out_evts[next_id++] = { .events = EPOLLIN,
							.data = data };
				if (next_id == max_evt)
					break;
			}
		}
		if (next_id > 0 || timeout == 0)
			break;
		if (pselect(0, nullptr, nullptr, nullptr, &ts, wait_mask) < 0)
			return -1;
	}
	return next_id;
}
