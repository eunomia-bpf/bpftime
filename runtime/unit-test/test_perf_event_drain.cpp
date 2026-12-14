/* SPDX-License-Identifier: MIT */
#include "catch2/catch_test_macros.hpp"

#if __linux__
#include "handler/perf_event_handler.hpp"
#include "common_def.hpp"

#include <boost/interprocess/managed_shared_memory.hpp>
#include <cstdint>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
constexpr size_t aligned_record_size(size_t payload_size)
{
	constexpr size_t alignment = sizeof(uint64_t);
	return (sizeof(bpftime::perf_sample_raw) + payload_size + alignment -
		1) &
	       ~(alignment - 1);
}

std::vector<uint8_t> make_payload(uint64_t seq, size_t size)
{
	std::vector<uint8_t> payload(size);
	for (size_t i = 0; i < size; ++i)
		payload[i] = static_cast<uint8_t>((seq + i) & 0xff);
	return payload;
}
} // namespace

TEST_CASE("drain_next_to_heap pops perf records into heap buffers",
	  "[perf_event][software_perf_event]")
{
	const std::string shm_name =
		"PerfEventDrainTestShm-" + std::to_string(getpid());
	const size_t shm_size = 16 * 1024 * 1024;
	shm_remove remover{ std::string(shm_name) };

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(), shm_size);
	auto *perf = shm.construct<bpftime::software_perf_event_data>(
		"perf")(0, 0, 0, shm);
	REQUIRE(perf != nullptr);

	const size_t ring_size = 64 * 1024;
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + ring_size) != nullptr);

	std::vector<uint8_t> record;

	SECTION("reports no data before the first output")
	{
		REQUIRE_FALSE(perf->has_data());
		REQUIRE_FALSE(perf->drain_next_to_heap(record));
	}

	SECTION("drains a batch in emission order with exact bytes")
	{
		constexpr size_t kPayloadSize = 48;
		constexpr int kCount = 8;
		for (int seq = 0; seq < kCount; ++seq) {
			auto payload = make_payload(seq, kPayloadSize);
			REQUIRE(perf->output_data(payload.data(),
						  payload.size()) == 0);
		}
		REQUIRE(perf->has_data());

		for (int seq = 0; seq < kCount; ++seq) {
			REQUIRE(perf->drain_next_to_heap(record));
			REQUIRE(record.size() ==
				aligned_record_size(kPayloadSize));
			const auto *sample = reinterpret_cast<
				const bpftime::perf_sample_raw *>(
				record.data());
			REQUIRE(sample->header.type == PERF_RECORD_SAMPLE);
			REQUIRE(sample->header.size == record.size());
			REQUIRE(sample->size ==
				record.size() -
					sizeof(bpftime::perf_sample_raw));
			auto expected = make_payload(seq, kPayloadSize);
			REQUIRE(memcmp(sample->data, expected.data(),
				       kPayloadSize) == 0);
		}
		REQUIRE_FALSE(perf->drain_next_to_heap(record));
		REQUIRE_FALSE(perf->has_data());
	}

	SECTION("keeps draining records that straddle the ring wrap")
	{
		// 56- and 112-byte records do not divide the 64 KiB ring, so
		// long enough emission forces records across the wrap point
		// and exercises read_wrapped()'s split-copy branch.
		constexpr size_t kSizes[] = { 40, 100 };
		constexpr int kIterations = 4000;
		uint64_t total_drained = 0;
		for (int seq = 0; seq < kIterations; ++seq) {
			const size_t payload_size = kSizes[seq & 1];
			auto payload = make_payload(seq, payload_size);
			REQUIRE(perf->output_data(payload.data(),
						  payload.size()) == 0);
			REQUIRE(perf->drain_next_to_heap(record));
			REQUIRE(record.size() ==
				aligned_record_size(payload_size));
			const auto *sample = reinterpret_cast<
				const bpftime::perf_sample_raw *>(
				record.data());
			REQUIRE(sample->header.type == PERF_RECORD_SAMPLE);
			REQUIRE(sample->size ==
				record.size() -
					sizeof(bpftime::perf_sample_raw));
			REQUIRE(memcmp(sample->data, payload.data(),
				       payload_size) == 0);
			++total_drained;
		}
		REQUIRE(total_drained == kIterations);
		REQUIRE_FALSE(perf->drain_next_to_heap(record));
		REQUIRE_FALSE(perf->has_data());
	}
}

#endif /* __linux__ */
