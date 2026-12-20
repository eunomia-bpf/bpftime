/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include <bpftime_runtime_rs.h>
#include <handler/map_handler.hpp>
#include "robust_shm_mutex.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using bpftime::lpm_trie_storage;

namespace
{
struct shm_guard {
	std::string name;
	~shm_guard()
	{
		boost::interprocess::shared_memory_object::remove(name.c_str());
	}
};

struct stats {
	int samples = 0;
	double mean_ns = 0.0;
	double median_ns = 0.0;
	double min_ns = 0.0;
	double max_ns = 0.0;
};

stats summarize(std::vector<double> vals)
{
	stats s;
	s.samples = static_cast<int>(vals.size());
	std::sort(vals.begin(), vals.end());
	s.min_ns = vals.front();
	s.max_ns = vals.back();
	s.mean_ns = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
	const size_t n = vals.size();
	s.median_ns = (n % 2 == 1) ? vals[n / 2] :
				     0.5 * (vals[n / 2 - 1] + vals[n / 2]);
	return s;
}

template <size_t DataBytes> struct fixed_key {
	uint32_t prefixlen;
	uint8_t data[DataBytes];
};

static inline void put_be32(uint8_t *dst, uint32_t v)
{
	dst[0] = static_cast<uint8_t>((v >> 24) & 0xff);
	dst[1] = static_cast<uint8_t>((v >> 16) & 0xff);
	dst[2] = static_cast<uint8_t>((v >> 8) & 0xff);
	dst[3] = static_cast<uint8_t>(v & 0xff);
}

static inline void put_be64(uint8_t *dst, uint64_t v)
{
	put_be32(dst, static_cast<uint32_t>(v >> 32));
	put_be32(dst + 4, static_cast<uint32_t>(v & 0xffffffffu));
}
// Benchmark forwards: writers take the recovering lock, lookups run lock-free
// straight through the Rust C ABI.
long bench_lpm_update(lpm_trie_storage *trie, const void *key,
		      const void *value, uint64_t flags)
{
	return bpftime::with_robust_shm_lock(
		true, true, trie->write_lock,
		[&]() -> long {
			return bpftime_runtime_rs_lpm_update(
				trie->pool.data(), key, value, flags);
		},
		"lpm_trie");
}

long bench_lpm_delete(lpm_trie_storage *trie, const void *key)
{
	return bpftime::with_robust_shm_lock(
		true, true, trie->write_lock,
		[&]() -> long {
			return bpftime_runtime_rs_lpm_delete(trie->pool.data(),
							     key);
		},
		"lpm_trie");
}

void *bench_lpm_lookup(lpm_trie_storage *trie, const void *key)
{
	return bpftime_runtime_rs_lpm_lookup(trie->pool.data(), key, nullptr);
}

template <size_t DataBytes>
void populate_and_bench(const char *label, uint32_t num_prefixes,
			uint32_t num_threads, uint32_t lookups_per_thread,
			int runs, bool with_writer)
{
	const std::string shm_name =
		"bpftime_lpm_bench_" + std::string(label) + "_" +
		std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	shm_guard guard{ shm_name };

	const uint32_t max_entries = num_prefixes + 512;
	const size_t shm_bytes =
		std::max<size_t>(16ULL << 20, size_t(max_entries) * 512);
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shm_name.c_str(), shm_bytes);

	constexpr uint32_t VAL_SIZE = 16;
	auto *trie = shm.construct<lpm_trie_storage>("trie")(
		bpftime::shm_init_ctx(shm),
		static_cast<unsigned int>(sizeof(fixed_key<DataBytes>)),
		VAL_SIZE, max_entries);

	std::vector<fixed_key<DataBytes>> probes;
	probes.reserve(num_prefixes);

	// Insert realistic hierarchical prefixes across DataBytes.
	for (uint32_t i = 0; i < num_prefixes; ++i) {
		fixed_key<DataBytes> k{};
		uint8_t val[VAL_SIZE]{};
		uint32_t val_id = i + 1;
		std::memcpy(val, &val_id, sizeof(val_id));

		if constexpr (DataBytes == 4) {
			uint32_t ip = (10u << 24) | ((i >> 8) << 16) |
				      ((i & 0xffu) << 8) | 0u;
			put_be32(k.data, ip);
			k.prefixlen = (i % 4 == 0) ? 16 : ((i % 4 == 1) ? 24 : 28);
		} else if constexpr (DataBytes == 12) {
			// 32-bit PID + 64-bit virtual address mapping range
			uint32_t pid = 1000u + (i % 8);
			uint64_t base = 0x00007f0000000000ULL +
					(uint64_t(i / 8) << 16);
			put_be32(k.data, pid);
			put_be64(k.data + 4, base);
			// Mix prefix lengths from /76 to /84 (matching page ranges)
			k.prefixlen = 76 + (i % 9);
		} else {
			uint64_t hi = 0x20010db800000000ULL | uint64_t(i >> 6);
			uint64_t lo = uint64_t(i & 0x3fu) << 48;
			put_be64(k.data, hi);
			put_be64(k.data + 8, lo);
			k.prefixlen = 64 + (i % 49);
		}
		if (bench_lpm_update(trie, &k, val, 0) != 0) {
			std::fprintf(stderr, "insert failed at %u\n", i);
			std::exit(1);
		}
		fixed_key<DataBytes> p = k;
		p.prefixlen = static_cast<uint32_t>(DataBytes * 8);
		p.data[DataBytes - 1] |= 0x05;
		probes.push_back(p);
	}

	// Warmup
	uint64_t warmup_sink = 0;
	for (uint32_t i = 0; i < 10000; ++i) {
		const void *res = bench_lpm_lookup(trie, &probes[i % num_prefixes]);
		if (res) {
			uint32_t v = 0;
			std::memcpy(&v, res, sizeof(v));
			warmup_sink += v;
		}
	}

	std::vector<double> ns_per_lookup;
	ns_per_lookup.reserve(static_cast<size_t>(runs));
	std::atomic<uint64_t> checksum{ warmup_sink };
	std::atomic<uint64_t> misses{ 0 };

	for (int r = 0; r < runs; ++r) {
		std::atomic<bool> stop_writer{ false };
		std::thread writer;
		if (with_writer) {
			writer = std::thread([&]() {
				uint32_t seq = 0;
				uint8_t val[VAL_SIZE]{};
				while (!stop_writer.load(
					std::memory_order_relaxed)) {
					fixed_key<DataBytes> k{};
					uint32_t slot = seq % 64;
					if constexpr (DataBytes == 12) {
						put_be32(k.data, 9999u);
						put_be64(k.data + 4,
							 0x00007e0000000000ULL +
								 (uint64_t(slot)
								  << 16));
						k.prefixlen = 80;
					}
					std::memcpy(val, &seq, sizeof(seq));
					bench_lpm_update(trie, &k, val, 0);
					bench_lpm_delete(trie, &k);
					++seq;
				}
			});
		}

		auto t0 = std::chrono::steady_clock::now();
		if (num_threads == 1) {
			uint64_t local_sum = 0;
			uint64_t local_miss = 0;
			for (uint32_t i = 0; i < lookups_per_thread; ++i) {
				const void *res = bench_lpm_lookup(trie, &probes[i % num_prefixes]);
				if (res) {
					uint32_t v = 0;
					std::memcpy(&v, res, sizeof(v));
					local_sum += v;
				} else {
					++local_miss;
				}
			}
			checksum.fetch_add(local_sum,
					   std::memory_order_relaxed);
			misses.fetch_add(local_miss, std::memory_order_relaxed);
		} else {
			std::vector<std::thread> threads;
			threads.reserve(num_threads);
			for (uint32_t t = 0; t < num_threads; ++t) {
				threads.emplace_back([&, t]() {
					uint64_t local_sum = 0;
					uint64_t local_miss = 0;
					uint32_t idx = (t * 997u) % num_prefixes;
					for (uint32_t i = 0;
					     i < lookups_per_thread; ++i) {
						const void *res =
							bench_lpm_lookup(trie, &probes[idx]);
						if (res) {
							uint32_t v = 0;
							std::memcpy(&v, res,
								    sizeof(v));
							local_sum += v;
						} else {
							++local_miss;
						}
						idx = (idx + 1 == num_prefixes) ?
							      0 :
							      idx + 1;
					}
					checksum.fetch_add(
						local_sum,
						std::memory_order_relaxed);
					misses.fetch_add(
						local_miss,
						std::memory_order_relaxed);
				});
			}
			for (auto &th : threads)
				th.join();
		}
		auto t1 = std::chrono::steady_clock::now();

		if (with_writer) {
			stop_writer.store(true, std::memory_order_relaxed);
			writer.join();
		}

		const double elapsed_ns =
			std::chrono::duration<double, std::nano>(t1 - t0)
				.count();
		const double total_lookups =
			double(num_threads) * double(lookups_per_thread);
		// Report per-thread average latency (= elapsed_ns / lookups_per_thread)
		// and throughput ns/op (= elapsed_ns / total_lookups).
		ns_per_lookup.push_back(elapsed_ns / double(lookups_per_thread));
		(void)total_lookups;
	}

	const stats st = summarize(ns_per_lookup);
	std::printf("%-22s runs=%2d threads=%u lookups/t=%6u mean=%7.2f ns "
		    "median=%7.2f ns min=%7.2f ns max=%7.2f ns misses=%llu "
		    "checksum=%llu\n",
		    label, st.samples, num_threads, lookups_per_thread,
		    st.mean_ns, st.median_ns, st.min_ns, st.max_ns,
		    static_cast<unsigned long long>(misses.load()),
		    static_cast<unsigned long long>(checksum.load()));

	shm.destroy_ptr(trie);
}
} // namespace

int main()
{
	populate_and_bench<4>("ipv4_4B_1t", 1024, 1, 200000, 10, false);
	populate_and_bench<12>("mapping_12B_1t", 4096, 1, 200000, 10, false);
	populate_and_bench<16>("ipv6_16B_1t", 2048, 1, 200000, 10, false);
	populate_and_bench<12>("mapping_12B_8t_read", 4096, 8, 200000, 10,
			       false);
	populate_and_bench<12>("mapping_12B_8t_rw", 4096, 8, 100000, 10, true);
	return 0;
}
