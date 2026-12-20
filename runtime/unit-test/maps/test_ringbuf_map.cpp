/* SPDX-License-Identifier: MIT */
#include <catch2/catch_test_macros.hpp>

#include "../common_def.hpp"
#include <cstdint>
#include <cstring>
#include <unistd.h>
#include <vector>
#include "perf_ring.h"
#include <atomic>
#include <latch>
#include <thread>

namespace
{
constexpr size_t HDR_SZ = 8;
constexpr int MAP_FD = 42;

int collect(void *ctx, void *data, size_t len)
{
	auto *out = static_cast<std::vector<std::vector<uint8_t>> *>(ctx);
	auto *p = static_cast<uint8_t *>(data);
	out->emplace_back(p, p + len);
	return 0;
}

void produce(bpftime::ringbuf_map_impl &m, size_t size, uint8_t fill)
{
	void *sample = ringbuf_test::reserve(m, size, MAP_FD);
	REQUIRE(sample != nullptr);
	// bpf_ringbuf_submit() recovers the map fd from the word right before
	// the sample, so it must be the fd stored in the header
	REQUIRE(static_cast<int32_t *>(sample)[-1] == MAP_FD);
	std::memset(sample, fill, size);
	ringbuf_test::submit(m, sample, false);
}
} // namespace

TEST_CASE("Ringbuf record whose header is the last 8 bytes of the ring is "
	  "delivered",
	  "[ringbuf_map]")
{
	test_managed_shm fixture("RingbufMapWrapTestShmCatch2", 1 << 20);
	auto &shm = fixture.shm;

	const uint32_t max_ent = getpagesize();
	bpftime::ringbuf_map_impl map(max_ent, shm);
	REQUIRE(ringbuf_test::reserve(map, 1ULL << 30, MAP_FD) == nullptr);
	REQUIRE(errno == E2BIG);
	REQUIRE(ringbuf_test::reserve(map, 1ULL << 31, MAP_FD) == nullptr);
	REQUIRE(errno == E2BIG);

	// 48 byte payloads take 56 bytes on the ring, and 56 divides
	// max_ent - 8 for 4 KiB pages: after filling the ring up to that point
	// the next header sits in the last 8 bytes.
	const size_t record = 48 + HDR_SZ;
	REQUIRE((max_ent - HDR_SZ) % record == 0);
	std::vector<std::vector<uint8_t>> got;
	for (size_t off = 0; off < max_ent - HDR_SZ; off += record)
		produce(map, 48, 0x11);
	REQUIRE(ringbuf_test::fetch(map, collect, &got) ==
		(int)((max_ent - HDR_SZ) / record));

	// This record straddles the end of the ring
	got.clear();
	produce(map, 16, 0xAB);
	produce(map, 16, 0xCD);
	REQUIRE(ringbuf_test::fetch(map, collect, &got) == 2);
	REQUIRE(got[0] == std::vector<uint8_t>(16, 0xAB));
	REQUIRE(got[1] == std::vector<uint8_t>(16, 0xCD));
}
namespace
{
struct tracked_handle {
	std::atomic<uint64_t> &destroyed;

	~tracked_handle()
	{
		destroyed.fetch_add(1, std::memory_order_relaxed);
	}
};

void release_tracked(void *h)
{
	delete static_cast<tracked_handle *>(h);
}
} // namespace

TEST_CASE("perf user ringbuf registry converges concurrent cold creation on "
	  "one handle without leaks",
	  "[ringbuf_map][maps]")
{
	constexpr std::size_t num_threads = 16;
	std::atomic<uint64_t> constructed{ 0 }, destroyed{ 0 };
	std::latch start_gate(num_threads);
	std::vector<void *> results(num_threads);
	std::vector<std::thread> threads;
	perf_ring_slot slots[PERF_RING_CAPACITY]{};
	for (std::size_t i = 0; i < num_threads; ++i)
		threads.emplace_back([&, i] {
			start_gate.arrive_and_wait();
			for (int j = 0; j < 2000; ++j) {
				perf_ring_slot *slot = nullptr;
				if (find_ring_slot(slots, 42, &slot))
					return;
				void *ring = get_ring(slot);
				if (!ring) {
					constructed.fetch_add(
						1, std::memory_order_relaxed);
					ring = publish_ring(
						slot,
						new tracked_handle{ destroyed },
						release_tracked);
				}
				results[i] = ring;
			}
		});
	for (auto &t : threads)
		t.join();
	REQUIRE(results[0] != nullptr);
	for (std::size_t i = 1; i < num_threads; ++i)
		REQUIRE(results[i] == results[0]);
	// Every handle that lost the publish race was released; exactly one
	// winner stays in the write-once table, and the test frees it directly.
	REQUIRE(destroyed.load() == constructed.load() - 1);
	release_tracked(results[0]);
	REQUIRE(destroyed.load() == constructed.load());
}

TEST_CASE(
	"perf user ringbuf registry retries creation and rejects invalid keys or a full table",
	"[ringbuf_map][maps]")
{
	perf_ring_slot slots[PERF_RING_CAPACITY]{};
	perf_ring_slot *slot = nullptr;
	errno = EAGAIN;
	REQUIRE(find_ring_slot(slots, 0, &slot) == -EPERM);
	REQUIRE(find_ring_slot(slots, -1, &slot) == -EPERM);
	REQUIRE(find_ring_slot(slots, 7, &slot) == 0);
	// A failed creation leaves the slot available for a retry.
	REQUIRE(get_ring(slot) == nullptr);
	for (int n = 1; n < PERF_RING_CAPACITY; ++n)
		REQUIRE(find_ring_slot(slots, n + 1000, &slot) == 0);
	REQUIRE(find_ring_slot(slots, 9999, &slot) == -ENOMEM);
	REQUIRE(find_ring_slot(slots, 7, &slot) == 0);
	std::atomic<uint64_t> destroyed{ 0 };
	auto *handle = new tracked_handle{ destroyed };
	REQUIRE(publish_ring(slot, handle, release_tracked) == handle);
	REQUIRE(get_ring(slot) == handle);
	release_tracked(handle);
	REQUIRE(destroyed.load() == 1);
}
