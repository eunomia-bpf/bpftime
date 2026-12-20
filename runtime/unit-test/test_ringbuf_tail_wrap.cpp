/* SPDX-License-Identifier: MIT */
#include <catch2/catch_test_macros.hpp>

#if __linux__
#include "bpftime_shm.hpp"
#include "bpftime_helper_group.hpp"
#include "common_def.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <linux/bpf.h>
#include <string>
#include <unistd.h>
#include <vector>

// Ringbuf records are 8-byte headers followed by the payload, both kept
// adjacent in a power-of-two data area. When a header lands in the very
// last 8 bytes of the ring, the payload no longer fits behind it inside
// the ring; the record must be kept contiguous instead of wrapping the
// payload back to the start of the data area.
TEST_CASE("ringbuf keeps tail-straddling records contiguous and consumable",
	  "[ringbuf]")
{
	test_global_shm session("RingbufTailShm");

	struct rec {
		uint64_t seq;
		uint8_t pad[40];
	};
	static_assert(sizeof(rec) == 48, "reproducer record size");

	// 48-byte records occupy 56 bytes on the ring (48 payload + 8
	// header), and 56 * 73 = 4088 = 4096 - 8, so record 74 puts its
	// header in the last 8 bytes of the ring.
	const int rb_fd = bpftime_maps_create(
		-1, "tail_wrap_ring",
		{ .type = BPF_MAP_TYPE_RINGBUF, .max_ents = 4096 });
	REQUIRE(rb_fd >= 0);

	uint64_t received = 0;
	auto drain = +[](void *ctx, void *data, size_t len) -> int {
		REQUIRE(len == sizeof(rec));
		auto *out = static_cast<uint64_t *>(ctx);
		const auto *r = static_cast<const rec *>(data);
		REQUIRE(r->seq == *out);
		(*out)++;
		return 0;
	};

	// Reserve + submit one record at a time and drain it, so every
	// record is written exactly at the current producer offset and the
	// wrap position is exercised deterministically.
	for (uint64_t seq = 0; seq < 200; ++seq) {
		rec sample{ seq, {} };
		if (seq % 2) {
			REQUIRE(bpf_ringbuf_output(rb_fd, uintptr_t(&sample),
						   sizeof(sample),
						   BPF_RB_NO_WAKEUP, 0) == 0);
		} else {
			auto payload = bpf_ringbuf_reserve(rb_fd, sizeof(rec),
							   0, 0, 0);
			REQUIRE(payload != 0);
			*reinterpret_cast<rec *>(payload) = sample;
			REQUIRE(bpf_ringbuf_submit(payload, 0, 0, 0, 0) == 0);
		}

		// bpf_ringbuf_query (134) sees the submitted record until it
		// is drained, including across the wrap.
		const uint64_t prod =
			bpf_ringbuf_query(rb_fd, BPF_RB_PROD_POS, 0, 0, 0);
		const uint64_t cons =
			bpf_ringbuf_query(rb_fd, BPF_RB_CONS_POS, 0, 0, 0);
		REQUIRE(prod - cons >= 8 + sizeof(rec));
		REQUIRE(bpf_ringbuf_query(rb_fd, BPF_RB_AVAIL_DATA, 0, 0, 0) ==
			prod - cons);

		const int drained =
			bpftime_poll_from_ringbuf(rb_fd, &received, drain);
		REQUIRE(drained == 1);
		REQUIRE(received == seq + 1);
		REQUIRE(bpf_ringbuf_query(rb_fd, BPF_RB_CONS_POS, 0, 0, 0) ==
			prod);
		REQUIRE(bpf_ringbuf_query(rb_fd, BPF_RB_AVAIL_DATA, 0, 0, 0) ==
			0);
	}
	auto discarded = bpf_ringbuf_reserve(rb_fd, sizeof(rec), 0, 0, 0);
	REQUIRE(discarded != 0);
	REQUIRE(bpf_ringbuf_discard(discarded, 0, 0, 0, 0) == 0);
	REQUIRE(bpftime_poll_from_ringbuf(rb_fd, &received, drain) == 0);
	REQUIRE(bpf_ringbuf_query(rb_fd, BPF_RB_AVAIL_DATA, 0, 0, 0) == 0);
	REQUIRE(int64_t(bpf_ringbuf_submit(8, 0, 0, 0, 0)) == -EINVAL);
	auto ids = bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
			   .get_helper_ids();
	REQUIRE(std::count(ids.begin(), ids.end(), 134) == 1);
	REQUIRE(bpf_ringbuf_query(rb_fd, BPF_RB_RING_SIZE, 0, 0, 0) == 4096);
	// Like the kernel, an unknown flag returns 0; so does a non-ringbuf fd.
	REQUIRE(bpf_ringbuf_query(rb_fd, 99, 0, 0, 0) == 0);
	REQUIRE(bpf_ringbuf_query(rb_fd + 1, BPF_RB_RING_SIZE, 0, 0, 0) == 0);
}

#endif /* __linux__ */
