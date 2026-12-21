// SPDX-License-Identifier: MIT
//
// Reservation lock semantics for the userspace ring buffer: multi-lap
// wraparound under concurrent in-process and forked producers, skipping a
// live holder, and SIGKILL holder recovery via the robust process-shared
// mutex. Records drain through the no_std Rust fetch function, which follows
// the same acquire-load / BUSY_BIT / roundup_len protocol as libbpf's
// ringbuf_process_ring().
#include "catch2/catch_test_macros.hpp"
#include "../common_def.hpp"
#include <algorithm>
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#if defined(__linux__)
#include <signal.h>
#include <sys/wait.h>
#endif

namespace
{
constexpr int MAP_FD = 7;
constexpr size_t RING_SIZE = 4096;
const size_t payload_sizes[] = { 16, 24, 48, 100, 200 };
struct record_header {
	uint64_t producer;
	uint64_t seq;
};

const bpftime_shm_lock_t *create_ring()
{
	REQUIRE(bpftime_maps_create(
			MAP_FD, "ring",
			{ .type = int(
				  bpftime::bpf_map_type::BPF_MAP_TYPE_RINGBUF),
			  .max_ents = RING_SIZE }) == MAP_FD);
	auto *rb=bpftime_map_lock(MAP_FD,0);
	REQUIRE(rb);
	return rb;
}

void produce(uint64_t producer, uint64_t seq)
{
	size_t size =
		payload_sizes[(producer + seq) % std::size(payload_sizes)];
	void *sample = nullptr;
	int err = 0;
	while (!(sample = bpftime_ring_reserve(MAP_FD,size,&err))) {
		REQUIRE((err == 0 || err == -ENOSPC));
		sched_yield();
	}
	record_header hdr{ producer, seq };
	std::memcpy(sample, &hdr, sizeof(hdr));
	bpftime_ringbuf_submit(MAP_FD,sample, false);
}

int collect(void *ctx, void *data, size_t)
{
	auto hdr = *static_cast<const record_header *>(data);
	static_cast<std::vector<std::vector<uint64_t>> *>(ctx)
		->at(hdr.producer)
		.push_back(hdr.seq);
	return 0;
}

template <typename Pred> void wait_until(Pred pred)
{
	auto deadline =
		std::chrono::steady_clock::now() + std::chrono::seconds(90);
	while (!pred()) {
		REQUIRE(std::chrono::steady_clock::now() < deadline);
		sched_yield();
	}
}
} // namespace

// Variable-size records cross many full ring laps while in-process threads
// (and, on Linux, forked processes sharing the segment) reserve
// concurrently; every record arrives exactly once with an intact sequence.
TEST_CASE("Ringbuf reserve survives multi-lap wraparound under contention",
	  "[ringbuf_map][reserve]")
{
	test_global_shm fixture("RingbufReserveWrapShm");create_ring();
	constexpr size_t nr_threads = 4;
	constexpr uint64_t per_thread = 1200;
#if defined(__linux__)
	constexpr size_t nr_children = 4;
	constexpr uint64_t per_child = 400;
#else
	constexpr size_t nr_children = 0;
	constexpr uint64_t per_child = 0;
#endif
	constexpr size_t nr_producers = nr_threads + nr_children;
	const uint64_t expected =
		nr_threads * per_thread + nr_children * per_child;
#if defined(__linux__)
	auto child_run=+[](uint64_t producer)->int{
		bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_OPEN_ONLY);
		if(!bpftime_is_ringbuf_map(MAP_FD))return 10;
		for (uint64_t i = 0; i < per_child; ++i)
			produce(producer, i);
		return 0;
	};
	std::vector<pid_t> children;
	for (size_t c = 0; c < nr_children; ++c) {
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0)
			_exit(child_run(nr_threads + c));
		children.push_back(pid);
	}
#endif
	std::vector<std::thread> threads;
	for (size_t t = 0; t < nr_threads; ++t)
		threads.emplace_back([&, t] {
			for (uint64_t i = 0; i < per_thread; ++i)
				produce(t, i);
		});
	// Delivery of `expected` records proves every producer (threads and
	// children) finished, since nothing is delivered before production.
	std::vector<std::vector<uint64_t>> delivered(nr_producers);
	uint64_t total = 0;
	wait_until([&] {
		total += bpftime_poll_from_ringbuf(MAP_FD,&delivered,collect);
		return total >= expected;
	});
	for (auto &th : threads)
		th.join();
#if defined(__linux__)
	for (pid_t child : children) {
		int status = 0;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
	}
#endif
	for (size_t p = 0; p < nr_producers; ++p) {
		auto &seqs = delivered[p];
		const uint64_t want = p >= nr_threads ? per_child : per_thread;
		REQUIRE(seqs.size() == want);
		std::sort(seqs.begin(), seqs.end());
		REQUIRE(std::adjacent_find(seqs.begin(), seqs.end()) ==
			seqs.end());
		REQUIRE(seqs.front() == 0);
		REQUIRE(seqs.back() == want - 1);
	}
}

TEST_CASE("Ringbuf reserve skips a live holder and preserves host errno",
	  "[ringbuf_map][reserve]")
{
	test_global_shm session("RingbufReserveLiveHolderShm");
	auto *rb = create_ring();
	{
		REQUIRE(bpftime_shm_lock_acquire(rb,true)==0);
		errno = EDOM;
		void *miss = bpftime_ringbuf_reserve(MAP_FD, 32);
		REQUIRE(errno == EDOM);
		REQUIRE_FALSE(miss);
		bpftime_shm_lock_release(rb);
	}
	void *sample = bpftime_ringbuf_reserve(MAP_FD, 32);
	REQUIRE(sample);
	bpftime_ringbuf_submit(MAP_FD, sample, 1);
}

#if defined(__linux__)
// A producer SIGKILLed while holding the lock leaves an abandoned mutex.
// Kernel PTHREAD_MUTEX_ROBUST marks the mutex on exit; lock_and_recover()
// handles EOWNERDEAD via pthread_mutex_consistent() and reservation continues.
TEST_CASE("Ringbuf reserve recovers a SIGKILLed lock holder",
	  "[ringbuf_map][reserve]")
{
	test_global_shm session("RingbufReserveDeadHolderShm");
	auto *rb = create_ring();
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		if(bpftime_shm_lock_acquire(rb,true)!=0)_exit(2);
		char ready = 'r';
		ssize_t written = write(pipefd[1], &ready, 1);
		(void)written;
		close(pipefd[1]);
		raise(SIGKILL);
		_exit(21);
	}
	close(pipefd[1]);
	char ready = 0;
	REQUIRE(read(pipefd[0], &ready, 1) == 1);
	close(pipefd[0]);
	int status = 0;
	wait_until([&] { return waitpid(child, &status, WNOHANG) == child; });
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(WTERMSIG(status) == SIGKILL);
	auto *sample = bpftime_ringbuf_reserve(MAP_FD, sizeof(record_header));
	REQUIRE(sample);
	record_header first{ 0, 1 };
	std::memcpy(sample, &first, sizeof(first));
	bpftime_ringbuf_submit(MAP_FD, sample, false);
	for (uint64_t i = 2; i < 20; ++i)
		produce(0, i);
	std::vector<std::vector<uint64_t>> delivered(1);
	uint64_t total = 0;
	wait_until([&] {
		total += bpftime_poll_from_ringbuf(MAP_FD,&delivered,collect);
		return total == 19;
	});
	auto &seqs = delivered[0];
	std::sort(seqs.begin(), seqs.end());
	REQUIRE(seqs.size() == 19);
	REQUIRE(seqs.front() == 1);
	REQUIRE(seqs.back() == 19);
}
#endif

TEST_CASE("Ringbuf skips discarded records and blocks consumption on BUSY",
	  "[ringbuf_map][conformance]")
{
	test_global_shm fixture("RingbufDiscardBusy");create_ring();
	struct item {
		uint64_t tag;
		size_t len;
	};
	auto fetch_cb = +[](void *ctx, void *data, size_t len) -> int {
		uint64_t tag = 0;
		if (len >= sizeof(tag))
			std::memcpy(&tag, data, sizeof(tag));
		static_cast<std::vector<item> *>(ctx)->push_back({ tag, len });
		return 0;
	};

	void *a = bpftime_ringbuf_reserve(MAP_FD,16);
	void *discarded = bpftime_ringbuf_reserve(MAP_FD,24);
	void *pending = bpftime_ringbuf_reserve(MAP_FD,16);
	void *behind = bpftime_ringbuf_reserve(MAP_FD,12);
	REQUIRE((a && discarded && pending && behind));
	uint64_t t1 = 0x11, t2 = 0x22, t3 = 0x33;
	std::memcpy(a, &t1, sizeof(t1));
	std::memcpy(behind, &t3, sizeof(t3));
	bpftime_ringbuf_submit(MAP_FD,a, false);
	bpftime_ringbuf_submit(MAP_FD,discarded, true); // discarded
	bpftime_ringbuf_submit(MAP_FD,behind, false);   // committed behind BUSY pending

	std::vector<item> got;
	REQUIRE(bpftime_poll_from_ringbuf(MAP_FD,&got,fetch_cb) == 1);
	REQUIRE((got.size() == 1 && got[0].tag == 0x11 && got[0].len == 16));
	// Consumer must not cross BUSY pending to reach behind.
	REQUIRE(bpftime_poll_from_ringbuf(MAP_FD,&got,fetch_cb) == 0);
	std::memcpy(pending, &t2, sizeof(t2));
	bpftime_ringbuf_submit(MAP_FD,pending, false);
	REQUIRE(bpftime_poll_from_ringbuf(MAP_FD,&got,fetch_cb) == 2);
	REQUIRE((got.size() == 3 && got[1].tag == 0x22 && got[2].tag == 0x33 &&
		 got[2].len == 12));
	REQUIRE_FALSE(bpftime_ready(MAP_FD));
}
