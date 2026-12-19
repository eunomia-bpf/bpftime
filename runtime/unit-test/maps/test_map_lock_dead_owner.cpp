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
#if defined(__linux__)
#include <signal.h>
#include <sys/mman.h>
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
	// QUEUE/STACK lock internally via robust_shm_recovering_mutex, so
	// holding map_lock does not block them, dup'd fds share the same lock,
	// and SIGKILL mid-operation recovers without poisoning.
	const std::string qname = "MapLockQueueShm-" + std::to_string(getpid());
	::shm_remove qremover(qname.c_str());
	managed_shared_memory qseg(create_only, qname.c_str(), 8 << 20);
	auto *qmgr = qseg.construct<handler_manager>("queue_lock_manager")(
		qseg, MIN_MAX_FD_COUNT);
	constexpr int qfd = 6, dupfd = 7;
	bpf_map_attr qattr{ .type = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_QUEUE,
			    .value_size = sizeof(uint64_t),
			    .max_ents = 64 };
	REQUIRE(qmgr->set_handler(qfd, bpf_map_handler(qfd, "rq", qseg, qattr),
				  qseg) == qfd);
	auto &qmap = std::get<bpf_map_handler>((*qmgr)[qfd]);
	REQUIRE(const_cast<bpf_map_handler &>(qmap).map_init(qseg) == 0);
	bpf_map_handler qdup_h(dupfd, "rq", qseg, qattr);
	qdup_h.share_map_impl_from(qmap);
	qmap.inc_map_refcount();
	REQUIRE(qmgr->set_handler(dupfd, std::move(qdup_h), qseg) == dupfd);
	auto &qdup = std::get<bpf_map_handler>((*qmgr)[dupfd]);

	// External map_lock is bypassed; dup'd descriptors share internal lock.
	constexpr uint64_t kBpfExist = 2;
	REQUIRE(qmap.get_map_lock().lock("global-held"));
	std::atomic<int> dup_err{ 0 };
	std::vector<std::thread> dup_workers;
	for (int t = 0; t < 4; ++t)
		dup_workers.emplace_back([&, t] {
			auto &a = (t & 1) ? qdup : qmap;
			auto &b = (t & 1) ? qmap : qdup;
			for (int i = 0; i < 2000; ++i) {
				uint64_t v = uint64_t(t * 10000 + i), out = 0;
				if (a.map_push_elem(&v, kBpfExist, true) != 0 ||
				    b.map_pop_elem(&out, true) != 0)
					dup_err.fetch_add(1);
			}
		});
	for (auto &th : dup_workers)
		th.join();
	qmap.get_map_lock().unlock();
	REQUIRE(dup_err.load() == 0);

	// SIGKILL during concurrent pushes/pops must never poison the queue
	// nor leave a phantom element. The child pushes i and then pops it, so
	// after the kill at most one element is live and it is the value the
	// child last announced in *last.
	auto *last = static_cast<volatile uint64_t *>(
		mmap(nullptr, sizeof(uint64_t), PROT_READ | PROT_WRITE,
		     MAP_SHARED | MAP_ANONYMOUS, -1, 0));
	REQUIRE(last != MAP_FAILED);
	for (uint64_t round = 1; round <= 200; ++round) {
		*last = 0;
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0) {
			for (uint64_t i = round << 32;; ++i) {
				uint64_t out = 0;
				*last = i;
				(void)qmap.map_push_elem(&i, kBpfExist, true);
				(void)qmap.map_pop_elem(&out, true);
			}
		}
		usleep(200 + (round % 20) * 100);
		REQUIRE(kill(child, SIGKILL) == 0);
		int status = 0;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(WIFSIGNALED(status));
		uint64_t out = 0;
		if (qdup.map_pop_elem(&out, true) == 0)
			REQUIRE(out == *last);
		REQUIRE(qmap.map_pop_elem(&out, true) != 0);
	}
	munmap(const_cast<uint64_t *>(last), sizeof(uint64_t));
	uint64_t v = 42, out = 0;
	REQUIRE(qmap.map_push_elem(&v, kBpfExist, true) == 0);
	REQUIRE(qdup.map_pop_elem(&out, true) == 0);
	REQUIRE(out == 42);
	qmgr->clear_id_at(dupfd, qseg);
	qmgr->clear_id_at(qfd, qseg);
	qseg.destroy_ptr(qmgr);
#endif
}
