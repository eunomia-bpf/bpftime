/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"

#include "handler/perf_event_handler.hpp"
#include "common_def.hpp"

#include <atomic>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined(__linux__)
#include <signal.h>
#include <sys/wait.h>
#endif

namespace
{
struct ring_payload {
	int event_index;
	int sequence;
};

constexpr size_t aligned_perf_record_size(size_t payload_size)
{
	constexpr size_t alignment = sizeof(uint64_t);
	return (sizeof(bpftime::perf_sample_raw) + payload_size +
		alignment - 1) &
	       ~(alignment - 1);
}

void copy_from_perf_ring(uint8_t *base, size_t ring_size, uint64_t offset,
			 void *dst, size_t size)
{
	uint8_t *copy_start = base + (offset & (ring_size - 1));
	if (size + copy_start <= base + ring_size) {
		memcpy(dst, copy_start, size);
	} else {
		size_t len_first = base + ring_size - copy_start;
		size_t len_second = size - len_first;
		memcpy(dst, copy_start, len_first);
		memcpy((uint8_t *)dst + len_first, base, len_second);
	}
}

} // namespace

#if defined(__linux__)

TEST_CASE("Software perf event ring accepts the child's output after fork",
	  "[perf_event][software_perf_event][ring]")
{
	const std::string shm_name =
		"SoftwarePerfForkTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(),
		16 * 1024 * 1024);
	auto *event = shm.construct<bpftime::software_perf_event_data>(
		"fork_perf")(0, 0, 0, shm);
	REQUIRE(event != nullptr);
	const size_t ring_size = 1024 * 1024;
	void *raw_buffer =
		event->ensure_mmap_buffer(getpagesize() + ring_size);
	REQUIRE(raw_buffer != nullptr);

	int parent_payload = 1;
	REQUIRE(event->output_data(&parent_payload,
				   sizeof(parent_payload)) == 0);

	const pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		// _exit skips destructors: the shared memory is owned and
		// cleaned up by the parent.
		auto *header = (perf_event_mmap_page *)raw_buffer;
		const uint64_t head_before = header->data_head;
		int child_payload = 2;
		if (event->output_data(&child_payload,
				       sizeof(child_payload)) != 0)
			_exit(3);
		if (header->data_head !=
		    head_before +
			    aligned_perf_record_size(sizeof(child_payload)))
			_exit(4);
		_exit(0);
	}

	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	// 3 = output failed in the child; 4 = the child's record was not
	// published into the shared ring.
	REQUIRE(WEXITSTATUS(status) == 0);

	REQUIRE(event->has_data());
	auto *header = (perf_event_mmap_page *)raw_buffer;
	auto *base = (uint8_t *)raw_buffer + getpagesize();
	std::vector<int> payloads;
	uint64_t tail = header->data_tail;
	const uint64_t head = header->data_head;
	while (tail < head) {
		bpftime::perf_sample_raw sample;
		copy_from_perf_ring(base, ring_size, tail, &sample,
				    sizeof(sample));
		REQUIRE(sample.header.type == PERF_RECORD_SAMPLE);
		int value = 0;
		copy_from_perf_ring(base, ring_size,
				    tail + sizeof(bpftime::perf_sample_raw),
				    &value, sizeof(value));
		payloads.push_back(value);
		tail += sample.header.size;
	}
	REQUIRE(payloads == std::vector<int>{ 1, 2 });
}

TEST_CASE("Software perf event ring recovers a SIGKILLed lock holder",
	  "[perf_event][software_perf_event][ring]")
{
	const std::string shm_name =
		"SoftwarePerfDeadHolderTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(),
		16 * 1024 * 1024);
	auto *event = shm.construct<bpftime::software_perf_event_data>(
		"dead_holder_perf")(0, 0, 0, shm);
	REQUIRE(event != nullptr);
	const size_t ring_size = 1024 * 1024;
	void *raw_buffer =
		event->ensure_mmap_buffer(getpagesize() + ring_size);
	REQUIRE(raw_buffer != nullptr);

	int first_payload = 1;
	REQUIRE(event->output_data(&first_payload,
				   sizeof(first_payload)) == 0);

	int pipefd[2]{ -1, -1 };
	REQUIRE(pipe(pipefd) == 0);
	const pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		(void)event->output_lock.lock_and_recover();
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
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(WTERMSIG(status) == SIGKILL);

	// The dead holder never published a partial record, so recover-and-
	// continue keeps the ring usable instead of tainting the lock.
	errno = 0;
	int second_payload = 2;
	REQUIRE(event->output_data(&second_payload,
				   sizeof(second_payload)) == 0);
	REQUIRE(event->has_data());

	auto *header = (perf_event_mmap_page *)raw_buffer;
	auto *base = (uint8_t *)raw_buffer + getpagesize();
	std::vector<int> payloads;
	uint64_t tail = header->data_tail;
	const uint64_t head = header->data_head;
	while (tail < head) {
		bpftime::perf_sample_raw sample;
		copy_from_perf_ring(base, ring_size, tail, &sample,
				    sizeof(sample));
		REQUIRE(sample.header.type == PERF_RECORD_SAMPLE);
		int value = 0;
		copy_from_perf_ring(base, ring_size,
				    tail + sizeof(bpftime::perf_sample_raw),
				    &value, sizeof(value));
		payloads.push_back(value);
		tail += sample.header.size;
	}
	REQUIRE(payloads == std::vector<int>{ 1, 2 });

	for (int i = 0; i < 100; ++i) {
		int more = 3 + i;
		REQUIRE(event->output_data(&more, sizeof(more)) == 0);
	}
}

TEST_CASE("Software perf event output fails open while the ring lock is held",
	  "[perf_event][software_perf_event][ring]")
{
	const std::string shm_name =
		"SoftwarePerfBusyLockTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(),
		16 * 1024 * 1024);
	auto *event = shm.construct<bpftime::software_perf_event_data>(
		"busy_perf")(0, 0, 0, shm);
	REQUIRE(event != nullptr);
	REQUIRE(event->ensure_mmap_buffer(getpagesize() + 64 * 1024) !=
		nullptr);

	(void)event->output_lock.lock_and_recover();
	int payload = 9;
	errno = 0;
	REQUIRE(event->output_data(&payload, sizeof(payload)) == -1);
	REQUIRE(errno == EBUSY);
	REQUIRE_FALSE(event->has_data());
	event->output_lock.unlock();

	errno = 0;
	REQUIRE(event->output_data(&payload, sizeof(payload)) == 0);
	REQUIRE(event->has_data());
}


TEST_CASE("Software perf event ring taints if a holder dies mid-resize",
	  "[perf_event][software_perf_event][ring]")
{
	const std::string shm_name =
		"SoftwarePerfResizeTaintTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(),
		16 * 1024 * 1024);
	auto *event = shm.construct<bpftime::software_perf_event_data>(
		"resize_taint_perf")(0, 0, 0, shm);
	REQUIRE(event != nullptr);
	REQUIRE(event->ensure_mmap_buffer(getpagesize() + 64 * 1024) !=
		nullptr);

	int pipefd[2]{ -1, -1 };
	REQUIRE(pipe(pipefd) == 0);
	const pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		(void)event->output_lock.lock_and_recover();
		event->resize_in_progress.store(1, std::memory_order_release);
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
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFSIGNALED(status));

	REQUIRE_FALSE(event->has_data());
	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	int payload = 42;
	errno = 0;
	REQUIRE(event->output_data(&payload, sizeof(payload)) == -1);
	REQUIRE(errno == EBUSY);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before + 1);
	errno = 0;
	REQUIRE(event->ensure_mmap_buffer(getpagesize() + 128 * 1024) ==
		nullptr);
	REQUIRE(errno == EBUSY);
}

#endif
