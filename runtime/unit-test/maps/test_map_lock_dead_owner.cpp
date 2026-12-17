// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <bpftime_handler.hpp>
#include <bpftime_shm.hpp>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "catch2/catch_test_macros.hpp"
#include "bpftime_handler.hpp"
#include "bpftime_shm.hpp"
#include "linux/bpf.h"
#ifndef BPF_F_NO_PREALLOC
#define BPF_F_NO_PREALLOC (1U << 0)
#endif
#include <chrono>
#if defined(__linux__)
#include <signal.h>
#include <sys/wait.h>
#endif
using namespace boost::interprocess;
using namespace bpftime;
namespace
{
constexpr int MAP_FD = 1;
struct lru_map_fixture {
	const std::string shm_name;
	shm_remove remover;
	managed_shared_memory segment;
	const bpf_map_handler *map = nullptr;
	lru_map_fixture()
		: shm_name("MapLockRobustShm-" + std::to_string(getpid())),
		  remover(shm_name.c_str()),
		  segment(create_only, shm_name.c_str(), 8 << 20)
	{
		auto *mgr = segment.construct<handler_manager>(
			"map_lock_robust_manager")(segment, MIN_MAX_FD_COUNT);
		REQUIRE(mgr->set_handler(
				MAP_FD,
				bpf_map_handler(
					MAP_FD,
					(int)bpftime::bpf_map_type::BPF_MAP_TYPE_LRU_HASH,
					sizeof(uint32_t), sizeof(uint64_t), 16,
					0, "robust_lru", segment),
				segment) == MAP_FD);
		auto *h = const_cast<bpf_map_handler *>(
			&std::get<bpf_map_handler>((*mgr)[MAP_FD]));
		REQUIRE(h->map_init(segment) == 0);
		map = h;
	}
};
} // namespace

TEST_CASE("LRU_HASH helper and syscall ops avoid the global map_lock like HASH",
	  "[map_lock][dead_owner]")
{
	lru_map_fixture fx;
	auto &map = *fx.map;
	std::atomic<bool> started{ false }, release{ false };
	std::thread holder([&] {
		REQUIRE(map.get_map_lock().lock("holder"));
		started.store(true, std::memory_order_release);
		while (!release.load(std::memory_order_acquire))
			std::this_thread::yield();
		map.get_map_lock().unlock();
	});
	while (!started.load(std::memory_order_acquire))
		std::this_thread::yield();
	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	std::atomic<int> succeeded{ 0 };
	std::array<std::thread, 2> waiters;
	for (int w = 0; w < 2; ++w)
		waiters[w] = std::thread([&, w] {
			uint32_t key = (uint32_t)(w + 1);
			uint64_t value = 0x1000 + (uint64_t)w;
			// The preallocated LRU backend locks its own write
			// stripe, so a held global map_lock must not block or
			// skip the helper path.
			if (map.map_update_elem(&key, &value, 0, false) == 0)
				succeeded.fetch_add(1,
						    std::memory_order_relaxed);
		});
	for (auto &t : waiters)
		t.join();
	REQUIRE(succeeded.load() == 2);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before);

	// The blocking syscall path bypasses map_lock as well.
	uint32_t sys_key = 9;
	uint64_t sys_val = 0x9000;
	REQUIRE(map.map_update_elem(&sys_key, &sys_val, 0, true) == 0);
	release.store(true, std::memory_order_release);
	holder.join();

	bpf_map_handler hmap(2, (int)bpftime::bpf_map_type::BPF_MAP_TYPE_HASH, 4, 8, 64,
			     0, "hmap", fx.segment);
	bpf_map_handler pcpu(3, (int)bpftime::bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH, 4,
			     8, 64, 0, "pcpu", fx.segment);
	bpf_map_handler perf(4, (int)bpftime::bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY,
			     4, 4, 8, 0, "perf", fx.segment);
	bpf_map_attr ba{};
	ba.type = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
	ba.value_size = 8;
	ba.max_ents = 32;
	ba.map_extra = 3;
	bpf_map_handler bloom(5, "bloom", fx.segment, ba);
	for (auto *m : { &hmap, &pcpu, &perf, &bloom }) {
		REQUIRE(m->map_init(fx.segment) == 0);
		REQUIRE(m->get_map_lock().lock("global-held"));
	}
	REQUIRE(hmap.map_update_elem(&sys_key, &sys_val, 0, false) == 0);
	REQUIRE(pcpu.map_update_elem(&sys_key, &sys_val, 0, false) == 0);
	int32_t slot0 = 0, pfd = 42;
	REQUIRE(perf.map_update_elem(&slot0, &pfd, 0, true) == 0);
	REQUIRE(*(const int32_t *)perf.map_lookup_elem(&slot0, false) == 42);
	REQUIRE(bloom.map_push_elem(&sys_val, 0, false) == 0);
	REQUIRE(bloom.map_peek_elem(&sys_val, false) == 0);
	for (auto *m : { &hmap, &pcpu, &perf, &bloom })
		m->get_map_lock().unlock();

	std::atomic<int> false_nulls{ 0 };
	std::vector<std::thread> readers;
	for (int t = 0; t < 8; ++t)
		readers.emplace_back([&, t] {
			for (int i = 0; i < 2000; ++i) {
				uint32_t k = (uint32_t)(100 + t);
				uint64_t v = (uint64_t)i;
				(void)hmap.map_update_elem(&k, &v, 0, false);
				if (!hmap.map_lookup_elem(&sys_key, false) ||
				    !pcpu.map_lookup_elem(&sys_key, false))
					false_nulls.fetch_add(1);
			}
		});
	for (auto &th : readers)
		th.join();
	REQUIRE(false_nulls.load() == 0);
	for (auto *m : { &hmap, &pcpu, &perf, &bloom })
		m->map_free(fx.segment);

#if defined(__linux__)
	// Container maps that still delegate to map_lock (QUEUE) must fail
	// open after an owner dies holding the lock: helper trylocks report
	// -EBUSY without clobbering errno, and the blocking path latches
	// EBUSY instead of aborting the host process. The handler must live
	// in the shared segment: a stack-local mutex would be copied
	// copy-on-write by fork and never observed as owner-dead.
	const std::string lock_shm_name =
		"MapLockQueueShm-" + std::to_string(getpid());
	::shm_remove qremover(lock_shm_name.c_str());
	managed_shared_memory qsegment(create_only, lock_shm_name.c_str(),
				       8 << 20);
	auto *qmgr = qsegment.construct<handler_manager>(
		"queue_lock_manager")(qsegment, MIN_MAX_FD_COUNT);
	constexpr int qfd = 6;
	REQUIRE(qmgr->set_handler(
			qfd,
			bpf_map_handler(qfd,
					(int)bpftime::bpf_map_type::BPF_MAP_TYPE_QUEUE, 0,
					sizeof(uint64_t), 16, 0, "robust_queue",
					qsegment),
			qsegment) == qfd);
	auto &qmap = std::get<bpf_map_handler>((*qmgr)[qfd]);
	REQUIRE(const_cast<bpf_map_handler &>(qmap).map_init(qsegment) == 0);
	int pipefd[2]{ -1, -1 };
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		if (!qmap.get_map_lock().lock("child"))
			_exit(30);
		char ready = 'r';
		(void)write(pipefd[1], &ready, 1);
		close(pipefd[1]);
		raise(SIGKILL);
		_exit(31);
	}
	close(pipefd[1]);
	char ready = 0;
	REQUIRE(read(pipefd[0], &ready, 1) == 1);
	close(pipefd[0]);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(WTERMSIG(status) == SIGKILL);
	uint64_t value = 42;
	errno = 0;
	REQUIRE(qmap.map_push_elem(&value, 0, false) == -EBUSY);
	REQUIRE(errno == 0);
	errno = 0;
	REQUIRE(qmap.map_pop_elem(&value, false) == -EBUSY);
	REQUIRE(errno == 0);
	errno = 0;
	REQUIRE(qmap.map_push_elem(&value, 0, true) == -1);
	REQUIRE(errno == EBUSY);
	qmgr->clear_id_at(qfd, qsegment);
	qsegment.destroy_ptr(qmgr);
#endif
}

namespace
{
constexpr int SRC_FD = 1;
constexpr int DUP_FD = 7;

struct lpm_key {
	uint32_t prefixlen;
	uint32_t addr;
};

struct dup_lock_fixture {
	const std::string shm_name;
	shm_remove remover;
	managed_shared_memory segment;
	handler_manager *mgr;
	const boost::interprocess::managed_shared_memory::size_type free_memory;
	dup_lock_fixture()
		: shm_name("DupMapSharedLock-" + std::to_string(getpid())),
		  remover(shm_name.c_str()),
		  segment(create_only, shm_name.c_str(), 8 << 20),
		  free_memory(segment.get_free_memory())
	{
		mgr = segment.construct<handler_manager>(
			"dup_map_lock_manager")(segment, MIN_MAX_FD_COUNT);
	}
};
} // namespace

// A map type whose handler takes map_lock, so a holder of the lock reached
// through one descriptor is observable through the other. QUEUE keeps
// should_lock = true; LPM_TRIE, HASH, LRU_HASH and the map-in-map types do
// not after #1024, #1027 and #1136, and lock inside their own impls instead.
TEST_CASE("dup'd queue descriptors share one map lock",
	  "[maps][map_lock][dup]")
{
	dup_lock_fixture fx;
	bpf_map_attr attr{};
	attr.type = static_cast<int>(bpftime::bpf_map_type::BPF_MAP_TYPE_QUEUE);
	attr.key_size = 0;
	attr.value_size = sizeof(uint32_t);
	attr.max_ents = 256;
	REQUIRE(fx.mgr->set_handler(
			SRC_FD,
			bpf_map_handler(SRC_FD, "queue_dup_lock", fx.segment,
					attr),
			fx.segment) == SRC_FD);
	auto &source = std::get<bpf_map_handler>((*fx.mgr)[SRC_FD]);

	bpf_map_handler duplicate(DUP_FD, source.name.c_str(), fx.segment,
				  source.attr);
	duplicate.share_map_impl_from(source);
	source.inc_map_refcount();
	REQUIRE(fx.mgr->set_handler(DUP_FD, std::move(duplicate),
				    fx.segment) == DUP_FD);
	auto &dup = std::get<bpf_map_handler>((*fx.mgr)[DUP_FD]);

	// Both descriptors must resolve to the same SHM mutex instance.
	REQUIRE(&source.get_map_lock() == &dup.get_map_lock());

	// A holder reached through one descriptor blocks the other descriptor
	// on syscall access and returns -EBUSY on non-blocking helper access.
	std::atomic<bool> waiter_entered{ false };
	REQUIRE(source.get_map_lock().lock("dup-source"));
	uint32_t busy_val = 1;
	REQUIRE(dup.map_push_elem(&busy_val, 0, false) == -EBUSY);
	std::thread waiter([&] {
		REQUIRE(dup.get_map_lock().lock("dup-waiter"));
		waiter_entered.store(true, std::memory_order_release);
		dup.get_map_lock().unlock();
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	REQUIRE_FALSE(waiter_entered.load(std::memory_order_acquire));
	source.get_map_lock().unlock();
	waiter.join();
	REQUIRE(waiter_entered.load(std::memory_order_acquire));

	// Concurrent syscall pushes and pops across both dup'd descriptors
	// serialize on the shared SHM lock and stay coherent: every thread
	// pushes before it pops, so no pop finds the queue empty, and what was
	// pushed is exactly what was popped.
	constexpr int kThreads = 4;
	constexpr int kIters = 5000;
	std::atomic<bool> go{ false };
	std::atomic<int> errors{ 0 };
	std::atomic<uint64_t> pushed_sum{ 0 };
	std::atomic<uint64_t> popped_sum{ 0 };
	std::vector<std::thread> workers;
	for (int t = 0; t < kThreads; ++t) {
		workers.emplace_back([&, t] {
			const bpf_map_handler &writer =
				(t % 2 == 0) ? source : dup;
			const bpf_map_handler &reader =
				(t % 2 == 0) ? dup : source;
			while (!go.load(std::memory_order_acquire))
				std::this_thread::yield();
			for (int i = 0; i < kIters; ++i) {
				uint32_t value = static_cast<uint32_t>(t + i);
				if (writer.map_push_elem(&value, 0, true) !=
				    0) {
					errors.fetch_add(1,
							 std::memory_order_relaxed);
					return;
				}
				pushed_sum.fetch_add(value,
						     std::memory_order_relaxed);
				uint32_t got = 0;
				if (reader.map_pop_elem(&got, true) != 0) {
					errors.fetch_add(1,
							 std::memory_order_relaxed);
					return;
				}
				popped_sum.fetch_add(got,
						     std::memory_order_relaxed);
			}
		});
	}
	go.store(true, std::memory_order_release);
	for (auto &th : workers)
		th.join();
	REQUIRE(errors.load(std::memory_order_relaxed) == 0);
	REQUIRE(pushed_sum.load() == popped_sum.load());
	uint32_t leftover = 0;
	REQUIRE(source.map_pop_elem(&leftover, true) != 0);

	fx.mgr->clear_id_at(DUP_FD, fx.segment);
	fx.mgr->clear_id_at(SRC_FD, fx.segment);
	fx.segment.destroy_ptr(fx.mgr);
	REQUIRE(fx.segment.get_free_memory() == fx.free_memory);
}

// LPM_TRIE takes no map_lock on either path (#1024); what a dup'd descriptor
// still has to share is the mutex identity, and its concurrent syscall
// updates and lookups have to stay coherent through both descriptors.
TEST_CASE("dup'd LPM trie descriptors share one map lock",
	  "[maps][map_lock][dup]")
{
	dup_lock_fixture fx;
	bpf_map_attr attr{};
	attr.type = static_cast<int>(bpftime::bpf_map_type::BPF_MAP_TYPE_LPM_TRIE);
	attr.key_size = sizeof(lpm_key);
	attr.value_size = sizeof(uint32_t);
	attr.max_ents = 256;
	attr.flags = BPF_F_NO_PREALLOC;
	REQUIRE(fx.mgr->set_handler(
			SRC_FD,
			bpf_map_handler(SRC_FD, "lpm_dup_lock", fx.segment, attr),
			fx.segment) == SRC_FD);
	auto &source = std::get<bpf_map_handler>((*fx.mgr)[SRC_FD]);

	bpf_map_handler duplicate(DUP_FD, source.name.c_str(), fx.segment,
				  source.attr);
	duplicate.share_map_impl_from(source);
	source.inc_map_refcount();
	REQUIRE(fx.mgr->set_handler(DUP_FD, std::move(duplicate),
				    fx.segment) == DUP_FD);
	auto &dup = std::get<bpf_map_handler>((*fx.mgr)[DUP_FD]);

	REQUIRE(&source.get_map_lock() == &dup.get_map_lock());

	constexpr int kThreads = 4;
	constexpr int kIters = 5000;
	constexpr int kKeysPerThread = 16;
	std::atomic<bool> go{ false };
	std::atomic<int> errors{ 0 };
	std::vector<std::thread> workers;
	for (int t = 0; t < kThreads; ++t) {
		workers.emplace_back([&, t] {
			const bpf_map_handler &writer =
				(t % 2 == 0) ? source : dup;
			const bpf_map_handler &reader =
				(t % 2 == 0) ? dup : source;
			while (!go.load(std::memory_order_acquire))
				std::this_thread::yield();
			for (int i = 0; i < kIters; ++i) {
				lpm_key key{ 32,
					     static_cast<uint32_t>(
						     t * kKeysPerThread +
						     i % kKeysPerThread) };
				uint32_t value = static_cast<uint32_t>(t + i);
				if (writer.map_update_elem(&key, &value,
							   BPF_ANY,
							   true) != 0) {
					errors.fetch_add(1,
							 std::memory_order_relaxed);
					return;
				}
				const uint32_t *got =
					static_cast<const uint32_t *>(
						reader.map_lookup_elem(&key,
								       true));
				if (got == nullptr || *got != value) {
					errors.fetch_add(1,
							 std::memory_order_relaxed);
					return;
				}
			}
		});
	}
	go.store(true, std::memory_order_release);
	for (auto &th : workers)
		th.join();
	REQUIRE(errors.load(std::memory_order_relaxed) == 0);

	fx.mgr->clear_id_at(DUP_FD, fx.segment);
	fx.mgr->clear_id_at(SRC_FD, fx.segment);
	fx.segment.destroy_ptr(fx.mgr);
	REQUIRE(fx.segment.get_free_memory() == fx.free_memory);
}
