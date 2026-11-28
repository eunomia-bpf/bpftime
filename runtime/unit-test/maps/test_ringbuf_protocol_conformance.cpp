// Protocol conformance regression for the userspace BPF ring buffer.
//
// The kernel ringbuf contract (kernel/bpf/ringbuf.c, libbpf
// ringbuf_process_ring()) that bpftime reimplements over shared memory:
//   - every submitted record is delivered exactly once, in reservation
//     order, with byte-exact payload and the reported length;
//   - discarded records carry BPF_RINGBUF_DISCARD_BIT, are skipped by the
//     consumer and still advance the consumer position;
//   - a record left in the BUSY state blocks consumption until committed;
//   - reserve() fails with ENOSPC once the outstanding bytes reach the ring
//     capacity, and draining makes the space available again;
//   - record slots are 8-byte aligned, so zero-sized and odd-sized payloads
//     round exactly like the kernel round_up(size + 8, 8).
//
// The existing suite covers contended multi-lap delivery, fork/SIGKILL lock
// recovery and the tail-straddling layout. These cases pin the remaining
// protocol edges deterministically against the real SHM-backed ring.

#include "../common_def.hpp"
#include <bpf_map/userspace/ringbuf_map.hpp>
#include <catch2/catch_test_macros.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

namespace
{
constexpr int MAP_FD = 42;
constexpr size_t RING_SIZE = 4096;

struct collected {
	std::vector<uint8_t> payload;
	size_t len = 0;
};

int collect_cb(void *ctx, void *data, size_t len)
{
	auto *out = static_cast<std::vector<collected> *>(ctx);
	const auto *p = static_cast<const uint8_t *>(data);
	out->push_back({ std::vector<uint8_t>(p, p + len), len });
	return 0;
}

// Deterministic xorshift so the sequence is reproducible on every run.
struct prng {
	uint64_t state;
	uint32_t next()
	{
		state ^= state << 13;
		state ^= state >> 7;
		state ^= state << 17;
		return static_cast<uint32_t>(state);
	}
};
} // namespace

TEST_CASE("ringbuf skips discarded records and keeps consuming",
	  "[ringbuf_map][conformance]")
{
	const std::string name =
		"RingbufConformanceDiscard-" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 1 << 20);
	bpftime::ringbuf_map_impl map(RING_SIZE, shm);
	auto rb = map.create_impl_shared_ptr();

	void *kept = rb->reserve(16, MAP_FD);
	REQUIRE(kept != nullptr);
	std::memset(kept, 0xAB, 16);
	rb->submit(kept, false);

	void *dropped = rb->reserve(24, MAP_FD);
	REQUIRE(dropped != nullptr);
	std::memset(dropped, 0xCD, 24);
	rb->submit(dropped, true); // discard

	void *kept2 = rb->reserve(8, MAP_FD);
	REQUIRE(kept2 != nullptr);
	std::memset(kept2, 0xEF, 8);
	rb->submit(kept2, false);

	std::vector<collected> got;
	REQUIRE(rb->fetch_data(collect_cb, &got) == 2);
	REQUIRE(got.size() == 2);
	REQUIRE(got[0].len == 16);
	REQUIRE(got[0].payload == std::vector<uint8_t>(16, 0xAB));
	REQUIRE(got[1].len == 8);
	REQUIRE(got[1].payload == std::vector<uint8_t>(8, 0xEF));

	// The discarded record advanced the consumer position, so a fresh
	// reservation round still works and the ring reports no data.
	REQUIRE_FALSE(rb->has_data());
	void *again = rb->reserve(32, MAP_FD);
	REQUIRE(again != nullptr);
	rb->submit(again, true);
	REQUIRE(rb->fetch_data(collect_cb, &got) == 0);
}

TEST_CASE("ringbuf blocks consumption on a BUSY record and resumes after submit",
  "[ringbuf_map][conformance]")
{
	const std::string name =
		"RingbufConformanceBusy-" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 1 << 20);
	bpftime::ringbuf_map_impl map(RING_SIZE, shm);
	auto rb = map.create_impl_shared_ptr();

	// Reservation order: A (committed), B (left BUSY), C (committed
	// behind B). A consumer that incorrectly skips BUSY records would
	// surface C early; a conforming consumer must stop at B and keep C
	// invisible until B is committed.
	void *first = rb->reserve(16, MAP_FD);
	REQUIRE(first != nullptr);
	std::memset(first, 0x11, 16);
	rb->submit(first, false);

	void *pending = rb->reserve(16, MAP_FD);
	REQUIRE(pending != nullptr);

	void *behind = rb->reserve(12, MAP_FD);
	REQUIRE(behind != nullptr);
	std::memset(behind, 0x33, 12);
	rb->submit(behind, false);

	// Only the committed A is visible while B stays BUSY; C must remain
	// invisible behind it even though it has already been submitted.
	REQUIRE(rb->has_data());
	std::vector<collected> got;
	REQUIRE(rb->fetch_data(collect_cb, &got) == 1);
	REQUIRE(got.size() == 1);
	REQUIRE(got[0].len == 16);
	REQUIRE(got[0].payload == std::vector<uint8_t>(16, 0x11));

	// A second fetch still cannot cross the BUSY header to reach C.
	std::vector<collected> blocked;
	REQUIRE(rb->fetch_data(collect_cb, &blocked) == 0);
	REQUIRE(blocked.empty());

	// Committing B unblocks delivery; B and then C are consumed in
	// reservation order.
	std::memset(pending, 0x22, 16);
	rb->submit(pending, false);
	REQUIRE(rb->fetch_data(collect_cb, &got) == 2);
	REQUIRE(got.size() == 3);
	REQUIRE(got[1].len == 16);
	REQUIRE(got[1].payload == std::vector<uint8_t>(16, 0x22));
	REQUIRE(got[2].len == 12);
	REQUIRE(got[2].payload == std::vector<uint8_t>(12, 0x33));
	REQUIRE_FALSE(rb->has_data());
}

TEST_CASE("ringbuf returns ENOSPC when full and recovers after draining",
	  "[ringbuf_map][conformance]")
{
	const std::string name =
		"RingbufConformanceFull-" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 1 << 20);
	bpftime::ringbuf_map_impl map(RING_SIZE, shm);
	auto rb = map.create_impl_shared_ptr();

	// Each record is 56 bytes (48 payload + 8 header); 73 fill 4088 of
	// 4096 bytes, leaving only a header-sized gap that fits no record.
	std::vector<void *> reserved;
	for (int i = 0; i < 73; ++i) {
		void *p = rb->reserve(48, MAP_FD);
		REQUIRE(p != nullptr);
		reserved.push_back(p);
	}
	errno = 0;
	REQUIRE(rb->reserve(48, MAP_FD) == nullptr);
	REQUIRE(errno == ENOSPC);

	for (void *p : reserved)
		rb->submit(p, false);
	std::vector<collected> got;
	REQUIRE(rb->fetch_data(collect_cb, &got) == 73);

	// All outstanding space is reclaimed after draining.
	void *after = rb->reserve(48, MAP_FD);
	REQUIRE(after != nullptr);
	rb->submit(after, false);
	REQUIRE(rb->fetch_data(collect_cb, &got) == 1);
}

TEST_CASE("ringbuf delivers randomized zero and odd-sized records across laps",
	  "[ringbuf_map][conformance]")
{
	const std::string name =
		"RingbufConformanceRandom-" + std::to_string(getpid());
	shm_remove remover(name.c_str());
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 1 << 20);
	bpftime::ringbuf_map_impl map(RING_SIZE, shm);
	auto rb = map.create_impl_shared_ptr();

	prng rng{ 0x9e3779b97f4a7c15ULL };
	// Include zero and odd sizes that stress 8-byte rounding; every
	// payload carries its record index so byte-exact, exactly-once
	// delivery can be checked across many ring laps.
	constexpr int total = 3000;
	std::vector<size_t> expected_sizes;
	expected_sizes.reserve(total);
	std::vector<collected> all;
	int produced = 0;
	while (produced < total) {
		const size_t size = rng.next() % 120; // 0..119
		void *sample = rb->reserve(size, MAP_FD);
		if (sample == nullptr) {
			// Ring full of committed records: drain and retry the
			// same size. BUSY records never exist here because
			// every successful reserve is submitted immediately.
			REQUIRE(errno == ENOSPC);
			size_t before = all.size();
			int got = rb->fetch_data(collect_cb, &all);
			REQUIRE(got > 0);
			REQUIRE(all.size() > before);
			continue;
		}
		auto *bytes = static_cast<uint8_t *>(sample);
		for (size_t b = 0; b < size; ++b)
			bytes[b] = static_cast<uint8_t>(produced + b);
		rb->submit(sample, false);
		expected_sizes.push_back(size);
		++produced;
	}

	for (;;) {
		size_t before = all.size();
		int n = rb->fetch_data(collect_cb, &all);
		REQUIRE(n >= 0);
		if (all.size() == before)
			break;
	}
	REQUIRE(all.size() == total);
	REQUIRE(expected_sizes.size() == total);
	for (size_t i = 0; i < all.size(); ++i) {
		REQUIRE(all[i].len == expected_sizes[i]);
		REQUIRE(all[i].payload.size() == expected_sizes[i]);
		for (size_t b = 0; b < all[i].len; ++b)
			REQUIRE(all[i].payload[b] ==
				static_cast<uint8_t>(i + b));
	}
}
