/* SPDX-License-Identifier: MIT */
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#if __linux__
#include "bpftime_shm.hpp"
#include "local_epoll.hpp"
#include "common_def.hpp"
#include "syscall_context.hpp"
#include <boost/scope_exit.hpp>
#include <array>
#include <csignal>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <linux/bpf.h>
#include <pthread.h>
#include <sys/epoll.h>
#include <string>
#include <unistd.h>
#include <vector>
#include <thread>
#include <chrono>

TEST_CASE("Epoll returns each ready registration once and restores signals",
	  "[epoll]")
{
	const bool ringbuf = GENERATE(false, true);
	const bool mixed_mask = GENERATE(false, true);
	struct wait_case {
		const char *name;
		int sources;
		int ready;
		int capacity;
		int timeout;
		int expected;
	};
	const auto test = GENERATE(
		wait_case{ "empty instance", 0, 0, 4, 0, 0 },
		wait_case{ "empty source", 1, 0, 4, 0, 0 },
		wait_case{ "ready poll", 1, 1, 4, 0, 1 },
		wait_case{ "ready finite wait", 1, 1, 4, 1000, 1 },
		wait_case{ "two ready polls", 2, 2, 4, 0, 2 },
		wait_case{ "two ready finite waits", 2, 2, 4, 1000, 2 },
		wait_case{ "poll capacity", 2, 2, 1, 0, 1 },
		wait_case{ "finite wait capacity", 2, 2, 1, 1000, 1 },
		wait_case{ "ready indefinite wait", 1, 1, 4, -1, 1 },
		wait_case{ "empty finite wait", 1, 0, 4, 1, 0 });
	CAPTURE(ringbuf, mixed_mask, test.name);

	sigset_t original;
	REQUIRE(pthread_sigmask(SIG_SETMASK, nullptr, &original) == 0);
	sigset_t before = original;
	REQUIRE(sigdelset(&before, SIGINT) == 0);
	REQUIRE(sigdelset(&before, SIGTERM) == 0);
	if (mixed_mask) {
		REQUIRE(sigaddset(&before, SIGTERM) == 0);
		REQUIRE(sigaddset(&before, SIGUSR1) == 0);
	}
	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const bool had_name = old_name != nullptr;
	const std::string previous_name = old_name ? old_name : "";
	const std::string name = "EpollTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	std::vector<int> fds;
	bool initialized = false;
	BOOST_SCOPE_EXIT_ALL(&)
	{
		pthread_sigmask(SIG_SETMASK, &original, nullptr);
		if (initialized) {
			for (int fd : fds) {
				if (fd >= 0) {
					bpftime_close(fd);
					close(fd);
				}
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
		if (had_name)
			setenv("BPFTIME_GLOBAL_SHM_NAME", previous_name.c_str(),
			       1);
		else
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	};
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	initialized = true;
	const int epoll_fd = bpftime_epoll_create();
	fds.push_back(epoll_fd);
	REQUIRE(epoll_fd >= 0);
	for (int i = 0; i < test.sources; ++i) {
		const int fd =
			ringbuf ? bpftime_maps_create(
					  -1, "epoll_ring",
					  { .type = BPF_MAP_TYPE_RINGBUF,
					    .max_ents = static_cast<uint32_t>(
						    getpagesize()) }) :
				  bpftime_add_software_perf_event(0, 0, 0);
		fds.push_back(fd);
		REQUIRE(fd >= 0);
		const epoll_data_t data{ .u64 = static_cast<uint64_t>(i + 1) };
		if (ringbuf) {
			REQUIRE(bpftime_add_ringbuf_fd_to_epoll(fd, epoll_fd,
								data) == 0);
			if (i < test.ready) {
				auto *payload = bpftime_ringbuf_reserve(
					fd, sizeof(uint64_t));
				REQUIRE(payload != nullptr);
				*static_cast<uint64_t *>(payload) = 42;
				bpftime_ringbuf_submit(fd, payload, 0);
			}
		} else {
			REQUIRE(bpftime_get_software_perf_event_raw_buffer(
					fd, 2 * getpagesize()) != nullptr);
			REQUIRE(bpftime_add_software_perf_event_fd_to_epoll(
					fd, epoll_fd, data) == 0);
			if (i < test.ready) {
				const uint64_t payload = 42;
				REQUIRE(bpftime_perf_event_output(
						fd, &payload,
						sizeof(payload)) == 0);
			}
		}
	}
	// Waiting must not consume data: unread sources remain ready next time.
	for (int repeat = 0; repeat < 2; ++repeat) {
		CAPTURE(repeat);
		std::array<epoll_event, 5> events;
		for (auto &event : events)
			event = { .events = EPOLLOUT, .data = { .u64 = 99 } };
		REQUIRE(pthread_sigmask(SIG_SETMASK, &before, nullptr) == 0);
		const int count = bpftime_epoll_wait(
			epoll_fd, events.data(), test.capacity, test.timeout);
		sigset_t after;
		const int mask_result =
			pthread_sigmask(SIG_SETMASK, nullptr, &after);
		// Restore immediately, including when testing the broken
		// implementation.
		REQUIRE(pthread_sigmask(SIG_SETMASK, &original, nullptr) == 0);
		REQUIRE(mask_result == 0);
		CHECK(count == test.expected);
		for (int signal = 1; signal < NSIG; ++signal) {
			CAPTURE(signal);
			CHECK(sigismember(&after, signal) ==
			      sigismember(&before, signal));
		}
		REQUIRE(count >= 0);
		REQUIRE(count <= test.capacity);
		bool seen[3] = {};
		for (int i = 0; i < count; ++i) {
			CHECK(events[i].events == EPOLLIN);
			const auto id = events[i].data.u64;
			REQUIRE(id >= 1);
			REQUIRE(id <= static_cast<uint64_t>(test.ready));
			CHECK_FALSE(seen[id]);
			seen[id] = true;
		}
		for (size_t i = test.capacity; i < events.size(); ++i) {
			CHECK(events[i].events == EPOLLOUT);
			CHECK(events[i].data.u64 == 99);
		}
	}
}

TEST_CASE("Epoll registrations follow dup, dup3 and close of map fds",
	  "[epoll][ringbuf][dup]")
{
	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const std::string prev = old_name ? old_name : "";
	const std::string name = "EpollDupShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	int fds[16];
	size_t fd_count = 0;
	auto track = [&](int fd) {
		REQUIRE(fd >= 0);
		fds[fd_count++] = fd;
		return fd;
	};
	auto close_tracked = [&](int fd) {
		bpftime_local_epoll_on_fd_close(fd);
		bpftime_close(fd);
		close(fd);
		for (size_t i = 0; i < fd_count; ++i)
			if (fds[i] == fd)
				fds[i] = -1;
	};
	BOOST_SCOPE_EXIT_ALL(&)
	{
		for (size_t i = 0; i < fd_count; ++i)
			if (fds[i] >= 0) {
				bpftime_local_epoll_on_fd_close(fds[i]);
				bpftime_close(fds[i]);
				close(fds[i]);
			}
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		if (old_name)
			setenv("BPFTIME_GLOBAL_SHM_NAME", prev.c_str(), 1);
		else
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	};
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	auto make_rb = [&]() {
		return track(bpftime_maps_create(
			-1, "epoll_dup_ring",
			{ .type = BPF_MAP_TYPE_RINGBUF,
			  .max_ents = static_cast<uint32_t>(getpagesize()) }));
	};
	auto submit = [](int fd) {
		auto *p = bpftime_ringbuf_reserve(fd, sizeof(uint64_t));
		REQUIRE(p != nullptr);
		*static_cast<uint64_t *>(p) = 42;
		bpftime_ringbuf_submit(fd, p, 0);
	};
	std::array<epoll_event, 4> events{};
	const int epfd = track(bpftime_epoll_create());

	SECTION("dup + close retargets ringbuf; closing unrelated fds keeps epoll")
	{
		const int ring = make_rb();
		REQUIRE(bpftime_add_ringbuf_fd_to_epoll(ring, epfd, { .u64 = 7 }) == 0);
		const int plain = dup(STDERR_FILENO);
		REQUIRE(plain >= 0);
		bpftime_local_epoll_on_fd_close(plain);
		bpftime_close(plain);
		close(plain);
		const int copy = track(bpftime_maps_dup(ring, -1));
		close_tracked(ring);
		CHECK(bpftime_is_epoll_handler(epfd) == 1);
		submit(copy);
		REQUIRE(bpftime_epoll_wait(epfd, events.data(), 4, 0) == 1);
		CHECK(events[0].data.u64 == 7);
	}
	SECTION("closing last ringbuf or software perf fd drops registration")
	{
		const int ring = make_rb();
		REQUIRE(bpftime_add_ringbuf_fd_to_epoll(ring, epfd, { .u64 = 7 }) == 0);
		close_tracked(ring);
		const int other = make_rb();
		submit(other);
		CHECK(bpftime_epoll_wait(epfd, events.data(), 4, 0) == 0);

		const int evt = bpftime_add_software_perf_event(0, 0, 0);
		REQUIRE(evt >= 0);
		REQUIRE(bpftime_get_software_perf_event_raw_buffer(evt, 2 * getpagesize()) != nullptr);
		REQUIRE(bpftime_add_software_perf_event_fd_to_epoll(evt, epfd, { .u64 = 9 }) == 0);
		close_tracked(evt);
		const int reused = track(bpftime_add_software_perf_event(0, 0, 0));
		REQUIRE(reused == evt);
		REQUIRE(bpftime_get_software_perf_event_raw_buffer(reused, 2 * getpagesize()) != nullptr);
		const uint64_t v = 42;
		REQUIRE(bpftime_perf_event_output(reused, &v, sizeof(v)) == 0);
		CHECK(bpftime_epoll_wait(epfd, events.data(), 4, 0) == 0);
	}
	SECTION("dup3 over epoll or registered ringbuf drops stale state")
	{
		const int registered = make_rb();
		REQUIRE(bpftime_add_ringbuf_fd_to_epoll(registered, epfd, { .u64 = 7 }) == 0);
		const int other = make_rb();
		bpftime_local_epoll_on_fd_close(registered);
		REQUIRE(bpftime_maps_dup(other, registered) == registered);
		submit(other);
		CHECK(bpftime_epoll_wait(epfd, events.data(), 4, 0) == 0);

		bpftime_local_epoll_on_fd_close(epfd);
		REQUIRE(bpftime_maps_dup(other, epfd) == epfd);
		CHECK(bpftime_is_epoll_handler(epfd) == 0);
		CHECK(bpftime_is_ringbuf_map(epfd) == 1);
	}
}

// Queue a real signal in the narrow gap after the pending-signal snapshot.
// Only the unit-test executable wraps sigpending; production has no test hook.
static thread_local bool epoll_signal_after_probe;
extern "C" int __real_sigpending(sigset_t *);
extern "C" int __wrap_sigpending(sigset_t *set)
{
	const int result = __real_sigpending(set);
	if (result == 0 && epoll_signal_after_probe) {
		epoll_signal_after_probe = false;
		raise(SIGINT);
	}
	return result;
}

static volatile std::sig_atomic_t epoll_signal_test_seen = 0;
static void epoll_signal_test_handler(int)
{
	epoll_signal_test_seen = 1;
}

TEST_CASE("Epoll interrupts ready and empty waits for signals",
	  "[epoll]")
{
	const int schedule = GENERATE(0, 1, 2);
	CAPTURE(schedule);
	const bool delayed = schedule == 1;
	const bool boundary = schedule == 2;
	std::thread sender;
	int send_result = 0;
	sigset_t original;
	REQUIRE(pthread_sigmask(SIG_SETMASK, nullptr, &original) == 0);
	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const bool had_name = old_name != nullptr;
	const std::string previous_name = old_name ? old_name : "";
	const std::string name = "EpollSignalShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	std::vector<int> fds;
	bool initialized = false;
	BOOST_SCOPE_EXIT_ALL(&)
	{
		epoll_signal_after_probe = false;
		if (sender.joinable())
			sender.join();
		// Drain while the signal is still blocked so a leftover pending
		// SIGINT (e.g. from the pre-fix implementation) cannot fire and
		// terminate the test process on the next unblock.
		sigset_t drain;
		sigemptyset(&drain);
		sigaddset(&drain, SIGINT);
		const timespec zero{ .tv_sec = 0, .tv_nsec = 0 };
		siginfo_t drained;
		while (sigtimedwait(&drain, &drained, &zero) >= 0) {
		}
		pthread_sigmask(SIG_SETMASK, &original, nullptr);
		struct sigaction reset;
		std::memset(&reset, 0, sizeof(reset));
		reset.sa_handler = SIG_DFL;
		sigaction(SIGINT, &reset, nullptr);
		if (initialized) {
			for (int fd : fds) {
				if (fd >= 0) {
					bpftime_close(fd);
					close(fd);
				}
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
		if (had_name)
			setenv("BPFTIME_GLOBAL_SHM_NAME", previous_name.c_str(),
			       1);
		else
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	};

	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	initialized = true;

	const int epoll_fd = bpftime_epoll_create();
	fds.push_back(epoll_fd);
	REQUIRE(epoll_fd >= 0);

	// Exercise both a ready source with a pending signal and an empty
	// source interrupted after the wait has started.
	const int evt_fd = bpftime_add_software_perf_event(0, 0, 0);
	fds.push_back(evt_fd);
	REQUIRE(evt_fd >= 0);
	REQUIRE(bpftime_get_software_perf_event_raw_buffer(
			evt_fd, 2 * getpagesize()) != nullptr);
	const epoll_data_t data{ .u64 = 1 };
	REQUIRE(bpftime_add_software_perf_event_fd_to_epoll(evt_fd, epoll_fd,
							    data) == 0);
	const uint64_t payload = 42;
	if (schedule == 0)
		REQUIRE(bpftime_perf_event_output(evt_fd, &payload,
						  sizeof(payload)) == 0);

	// Pending signals cover the ready path; delayed signals cover the
	// sleeping path without generating any BPF traffic.
	sigset_t block;
	sigemptyset(&block);
	sigaddset(&block, SIGINT);
	REQUIRE(pthread_sigmask(schedule ? SIG_UNBLOCK : SIG_BLOCK,
			       &block, nullptr) == 0);
	struct sigaction sa;
	std::memset(&sa, 0, sizeof(sa));
	sa.sa_handler = epoll_signal_test_handler;
	REQUIRE(sigaction(SIGINT, &sa, nullptr) == 0);
	epoll_signal_test_seen = 0;
	if (boundary) {
		epoll_signal_after_probe = true;
	} else if (delayed) {
		const auto waiter = pthread_self();
		sender = std::thread([&send_result, waiter] {
			std::this_thread::sleep_for(std::chrono::milliseconds(30));
			send_result = pthread_kill(waiter, SIGINT);
		});
	} else {
		REQUIRE(raise(SIGINT) == 0);
		sigset_t pending;
		REQUIRE(sigpending(&pending) == 0);
		REQUIRE(sigismember(&pending, SIGINT) == 1);
	}

	// Both paths must return EINTR and run the handler exactly as the
	// existing pending-signal path does, rather than losing interruption.
	errno = 0;
	std::array<epoll_event, 4> events;
	const int count = bpftime_epoll_wait(epoll_fd, events.data(),
					     events.size(), 1000);
	const int wait_errno = errno;
	if (sender.joinable())
		sender.join();
	CHECK(send_result == 0);
	CHECK(count == -1);
	CHECK(wait_errno == EINTR);
	CHECK(epoll_signal_test_seen == 1);
	sigset_t after;
	REQUIRE(sigpending(&after) == 0);
	CHECK(sigismember(&after, SIGINT) == 0);
}
// The syscall context resolves epoll_wait through dlsym, which this test
// binary wraps (test_tracepoint_id.cpp). When armed, raise SIGINT right
// before the context's non-blocking kernel poll: outside the userspace
// wait's own sleep, where the host handler used to run without EINTR.
static thread_local bool epoll_signal_before_kernel_poll;
extern "C" int bpftime_test_epoll_wait(int epfd, struct epoll_event *evt,
				       int maxevents, int timeout)
{
	if (epoll_signal_before_kernel_poll) {
		epoll_signal_before_kernel_poll = false;
		raise(SIGINT);
	}
	return epoll_wait(epfd, evt, maxevents, timeout);
}

TEST_CASE("Emulated epoll_wait reports a stop signal between its polls as EINTR",
	  "[epoll][syscall-server]")
{
	sigset_t original;
	REQUIRE(pthread_sigmask(SIG_SETMASK, nullptr, &original) == 0);
	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const bool had_name = old_name != nullptr;
	const std::string previous_name = old_name ? old_name : "";
	const std::string name =
		"EpollStopSignalShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	int epfd = -1;
	BOOST_SCOPE_EXIT_ALL(&)
	{
		epoll_signal_before_kernel_poll = false;
		sigset_t drain;
		sigemptyset(&drain);
		sigaddset(&drain, SIGINT);
		pthread_sigmask(SIG_BLOCK, &drain, nullptr);
		const timespec zero{ .tv_sec = 0, .tv_nsec = 0 };
		siginfo_t drained;
		while (sigtimedwait(&drain, &drained, &zero) >= 0) {
		}
		pthread_sigmask(SIG_SETMASK, &original, nullptr);
		struct sigaction reset;
		std::memset(&reset, 0, sizeof(reset));
		reset.sa_handler = SIG_DFL;
		sigaction(SIGINT, &reset, nullptr);
		if (epfd >= 0) {
			// The release hook closes the real kernel epoll fd.
			bpftime_close(epfd);
		}
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		if (had_name)
			setenv("BPFTIME_GLOBAL_SHM_NAME", previous_name.c_str(),
			       1);
		else
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	};
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	syscall_context ctx;
	epfd = ctx.handle_epoll_create1(EPOLL_CLOEXEC);
	REQUIRE(epfd >= 0);
	REQUIRE(bpftime_is_epoll_handler(epfd));

	struct sigaction sa;
	std::memset(&sa, 0, sizeof(sa));
	sa.sa_handler = epoll_signal_test_handler;
	REQUIRE(sigaction(SIGINT, &sa, nullptr) == 0);
	sigset_t unblock;
	sigemptyset(&unblock);
	sigaddset(&unblock, SIGINT);
	REQUIRE(pthread_sigmask(SIG_UNBLOCK, &unblock, nullptr) == 0);
	epoll_signal_test_seen = 0;
	epoll_signal_before_kernel_poll = true;

	// bpftrace 0.14 leaves its poll loop only when epoll_wait fails with
	// EINTR, so a handler that runs while the wait times out with 0 makes
	// it wait forever.
	errno = 0;
	std::array<epoll_event, 4> events;
	const int count =
		ctx.handle_epoll_wait(epfd, events.data(), events.size(), 100);
	const int wait_errno = errno;
	CHECK_FALSE(epoll_signal_before_kernel_poll);
	CHECK(count == -1);
	CHECK(wait_errno == EINTR);
	CHECK(epoll_signal_test_seen == 1);
	sigset_t mask_after;
	REQUIRE(pthread_sigmask(SIG_SETMASK, nullptr, &mask_after) == 0);
	CHECK(sigismember(&mask_after, SIGINT) == 0);
	CHECK(sigismember(&mask_after, SIGTERM) ==
	      sigismember(&original, SIGTERM));
}
#endif
