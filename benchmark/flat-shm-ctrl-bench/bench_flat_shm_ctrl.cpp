/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */

// A/B micro-benchmark: handler metadata reads.
//   A (master path): boost::interprocess managed_shared_memory +
//      handler_manager variant lookup + boost_shm_string name access.
//   B (this PR): flat <prefix>_ctrl slot read through the no_std Rust ABI.
// Both paths run against the same number of slots and the same read pattern.

#include "bpftime_runtime_rs.h"
#include "bpftime_shm_safe.hpp"
#include "handler/handler_manager.hpp"
#include "handler/map_handler.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using clock_ty = std::chrono::steady_clock;

namespace
{
constexpr size_t SLOT_COUNT = 512;
constexpr size_t ITERATIONS = 2'000'000;

struct slot_meta {
	int type;
	uint32_t key_size;
	uint32_t value_size;
	uint64_t max_entries;
};

uint64_t now_ns()
{
	return static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			clock_ty::now().time_since_epoch())
			.count());
}
} // namespace

int main()
{
	const std::string seg_name =
		"bpftime_flat_ctrl_bench_" + std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(seg_name.c_str());
	const std::string ctrl_name = "/" + seg_name + "_ctrl";

	// --- Path A fixtures: Boost managed segment + handler_manager ---
	boost::interprocess::managed_shared_memory segment(
		boost::interprocess::create_only, seg_name.c_str(),
		size_t(64) << 20);
	auto *manager = segment.construct<bpftime::handler_manager>(
		bpftime::DEFAULT_GLOBAL_HANDLER_NAME)(segment, SLOT_COUNT);
	std::vector<slot_meta> metas;
	metas.reserve(SLOT_COUNT);
	for (size_t i = 0; i < SLOT_COUNT; ++i) {
		bpftime::bpf_map_attr attr;
		attr.type = static_cast<int>(bpftime::bpf_map_type::BPF_MAP_TYPE_HASH);
		attr.key_size = 4;
		attr.value_size = 8;
		attr.max_ents = 128 + static_cast<uint32_t>(i);
		attr.flags = 0;
		char name[BPFTIME_RS_CTRL_NAME_LEN];
		snprintf(name, sizeof(name), "bench_map_%zu", i);
		int rc = manager->set_handler(
			static_cast<int>(i),
			bpftime::bpf_map_handler(static_cast<int>(i), name,
						 segment, attr),
			segment);
		// set_handler returns the assigned fd on success (== i) and a
		// negative errno on failure; only the latter is an error.
		if (rc != static_cast<int>(i)) {
			std::fprintf(stderr, "set_handler failed at %zu: %d\n",
				     i, rc);
			return 1;
		}
		metas.push_back({ attr.type, attr.key_size, attr.value_size,
				  attr.max_ents });
	}

	// --- Path B fixtures: flat Rust ctrl segment, same slots ---
	uint8_t *ctrl_raw = nullptr;
	if (bpftime_rs_region_create(ctrl_name.c_str(),
				     bpftime_rs_ctrl_size(), &ctrl_raw) != 0) {
		std::fprintf(stderr, "flat ctrl create failed\n");
		return 1;
	}
	auto *ctrl = reinterpret_cast<bpftime_rs_ctrl_segment *>(ctrl_raw);
	if (bpftime_rs_ctrl_init(ctrl, 1) != 0) {
		std::fprintf(stderr, "flat ctrl init failed\n");
		return 1;
	}
	for (size_t i = 0; i < SLOT_COUNT; ++i) {
		char name[BPFTIME_RS_CTRL_NAME_LEN];
		snprintf(name, sizeof(name), "bench_map_%zu", i);
		int rc = bpftime_rs_ctrl_slot_set(
			ctrl, static_cast<uint32_t>(i),
			BPFTIME_RS_KIND_MAP, metas[i].type, 0,
			metas[i].key_size, metas[i].value_size,
			metas[i].max_entries, 0, 0, name);
		if (rc != 0) {
			std::fprintf(stderr, "slot_set failed at %zu: %d\n", i,
				     rc);
			return 1;
		}
	}

	// Deterministic pseudo-random slot sequence shared by both paths.
	std::vector<uint32_t> order(ITERATIONS);
	uint32_t x = 0x12345678u;
	for (size_t i = 0; i < ITERATIONS; ++i) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		order[i] = x % static_cast<uint32_t>(SLOT_COUNT);
	}

	volatile uint64_t sink = 0;

	// A: Boost variant + boost_shm_string path.
	uint64_t t0 = now_ns();
	for (size_t i = 0; i < ITERATIONS; ++i) {
		const auto &h = manager->get_handler(
			static_cast<int>(order[i]));
		const auto *map =
			std::get_if<bpftime::bpf_map_handler>(&h);
		if (map == nullptr)
			return 2;
		sink = sink + (static_cast<uint64_t>(map->attr.key_size) +
			       map->attr.max_ents +
			       static_cast<uint64_t>(strnlen(
				       map->name, sizeof(map->name))));
	}
	uint64_t boost_ns = now_ns() - t0;

	// B: flat Rust ctrl slot path.
	bpftime_rs_ctrl_slot_view view{ };
	uint64_t t1 = now_ns();
	for (size_t i = 0; i < ITERATIONS; ++i) {
		uint32_t kind = bpftime_rs_ctrl_slot_get(
			ctrl, order[i], &view);
		if (kind != BPFTIME_RS_KIND_MAP)
			return 3;
		sink = sink + (static_cast<uint64_t>(view.key_size) +
			       view.max_entries);
	}
	uint64_t flat_ns = now_ns() - t1;

	const double boost_per = double(boost_ns) / ITERATIONS;
	const double flat_per = double(flat_ns) / ITERATIONS;
	std::printf("slots=%zu iterations=%zu sink=%llu\n", SLOT_COUNT,
		    ITERATIONS, static_cast<unsigned long long>(sink));
	std::printf("A boost handler read: %llu ns total, %.3f ns/op\n",
		    static_cast<unsigned long long>(boost_ns), boost_per);
	std::printf("B flat ctrl read:     %llu ns total, %.3f ns/op\n",
		    static_cast<unsigned long long>(flat_ns), flat_per);
	std::printf("speedup: %.2fx\n", boost_per / flat_per);

	bpftime_rs_region_unmap(ctrl_raw, bpftime_rs_ctrl_size());
	bpftime_rs_region_unlink(ctrl_name.c_str());
	boost::interprocess::shared_memory_object::remove(seg_name.c_str());
	return 0;
}
