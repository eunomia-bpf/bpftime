// SPDX-License-Identifier: MIT
#include "unit-test/common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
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
using namespace bpftime;
namespace
{
constexpr int MAP_FD = 1;
} // namespace

TEST_CASE("LRU_HASH helper and syscall ops avoid the global map_lock like HASH",
	  "[map_lock][dead_owner]")
{
	test_global_shm fixture("MapLockRobustShm");
const int map=bpftime_maps_create(7,"map",{.type=int(9),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(16),.flags=0}); REQUIRE(map==7);
    auto *lock=bpftime_map_lock(map,15);
    REQUIRE(lock);
    std::atomic<bool> started{ false }, release{ false };
	std::thread holder([&] {
		REQUIRE(bpftime_shm_lock_acquire(lock,true)==0);
		started.store(true, std::memory_order_release);
		while (!release.load(std::memory_order_acquire))
			std::this_thread::yield();
		bpftime_shm_lock_release(lock);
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
			if (bpftime_map_update_elem_with_origin(map, &key, &value, 0, false) == 0)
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
	REQUIRE(bpftime_map_update_elem_with_origin(map, &sys_key, &sys_val, 0, true) == 0);
	release.store(true, std::memory_order_release);
	holder.join();

	const int hmap=bpftime_maps_create(2,"hmap",{.type=int(1),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(64),.flags=0}); REQUIRE(hmap==2);const int pcpu=bpftime_maps_create(3,"pcpu",{.type=int(5),.key_size=uint32_t(4),.value_size=uint32_t(8),.max_ents=uint32_t(64),.flags=0}); REQUIRE(pcpu==3);const int perf=bpftime_maps_create(4,"perf",{.type=int(4),.key_size=uint32_t(4),.value_size=uint32_t(4),.max_ents=uint32_t(8),.flags=0}); REQUIRE(perf==4);bpf_map_attr ba{};
	ba.type = (int)bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
	ba.value_size = 8;
	ba.max_ents = 32;
	ba.map_extra = 3;
	int bloom=bpftime_maps_create(5,"bloom",ba); REQUIRE(bloom==5);
	REQUIRE(bpftime_map_update_elem_with_origin(hmap, &sys_key, &sys_val, 0, false) == 0);
	REQUIRE(bpftime_map_update_elem_with_origin(pcpu, &sys_key, &sys_val, 0, false) == 0);
	int32_t slot0 = 0, pfd = 42;
	REQUIRE(bpftime_map_update_elem_with_origin(perf, &slot0, &pfd, 0, true) == 0);
	REQUIRE(*(const int32_t *)bpftime_map_lookup_elem_with_origin(perf, &slot0, false) == 42);
	REQUIRE(bpftime_map_apply(bloom,5,nullptr,&sys_val,0, false) == 0);
	REQUIRE(bpftime_map_apply(bloom,6,nullptr,&sys_val,0,false) == 0);
	std::atomic<int> false_nulls{ 0 };
	std::vector<std::thread> readers;
	for (int t = 0; t < 8; ++t)
		readers.emplace_back([&, t] {
			for (int i = 0; i < 2000; ++i) {
				uint32_t k = (uint32_t)(100 + t);
				uint64_t v = (uint64_t)i;
				(void)bpftime_map_update_elem_with_origin(hmap, &k, &v, 0, false);
				if (!bpftime_map_lookup_elem_with_origin(hmap, &sys_key, false) ||
				    !bpftime_map_lookup_elem_with_origin(pcpu, &sys_key, false))
					false_nulls.fetch_add(1);
			}
		});
	for (auto &th : readers)
		th.join();
	REQUIRE(false_nulls.load() == 0);
	bpftime_close(map);
	constexpr int qfd = 6, dupfd = 7;
	bpf_map_attr qattr{ .type = (int)bpf_map_type::BPF_MAP_TYPE_QUEUE,
			    .value_size = sizeof(uint64_t),
			    .max_ents = 64 };
	const int qmap=bpftime_maps_create(qfd,"rq",qattr);
    REQUIRE(qmap==qfd);
    const int qdup=bpftime_maps_dup(qfd,dupfd);
    REQUIRE(qdup==dupfd);
    REQUIRE(bpftime_map_lock(qmap,0)==bpftime_map_lock(qdup,0));
    constexpr uint64_t kBpfExist = 2;
	std::atomic<int> dup_err{ 0 };
	std::vector<std::thread> dup_workers;
	for (int t = 0; t < 4; ++t)
		dup_workers.emplace_back([&, t] {
			auto &a = (t & 1) ? qdup : qmap;
			auto &b = (t & 1) ? qmap : qdup;
			for (int i = 0; i < 2000; ++i) {
				uint64_t v = uint64_t(t * 10000 + i), out = 0;
				if (bpftime_map_apply(a,5,nullptr,&v,kBpfExist, true) != 0 ||
				    bpftime_map_apply(b,7,nullptr,&out,0,true) != 0)
					dup_err.fetch_add(1);
			}
		});
	for (auto &th : dup_workers)
		th.join();
	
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
				(void)bpftime_map_apply(qmap,5,nullptr,&i,kBpfExist, true);
				(void)bpftime_map_apply(qmap,7,nullptr,&out,0,true);
			}
		}
		usleep(200 + (round % 20) * 100);
		REQUIRE(kill(child, SIGKILL) == 0);
		int status = 0;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(WIFSIGNALED(status));
		uint64_t out = 0;
		if (bpftime_map_apply(qdup,7,nullptr,&out,0,true) == 0)
			REQUIRE(out == *last);
		REQUIRE(bpftime_map_apply(qmap,7,nullptr,&out,0,true) != 0);
	}
	munmap(const_cast<uint64_t *>(last), sizeof(uint64_t));
	uint64_t v = 42, out = 0;
	REQUIRE(bpftime_map_apply(qmap,5,nullptr,&v,kBpfExist, true) == 0);
	REQUIRE(bpftime_map_apply(qdup,7,nullptr,&out,0,true) == 0);
	REQUIRE(out == 42);
	bpftime_close(qdup); bpftime_close(qmap);
}
