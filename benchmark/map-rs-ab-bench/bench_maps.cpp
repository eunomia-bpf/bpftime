/* SPDX-License-Identifier: MIT
 *
 * A/B microbenchmark for the userspace map facades. Compiled against both
 * origin/master (legacy C++ map implementations) and the no_std Rust crate
 * build from identical source, flags and machine, so the only variable is the
 * implementation behind the stable facade API. Every map lives inside one
 * Boost managed_shared_memory segment, exactly as in production. Only facade
 * classes whose constructor and method signatures are unchanged between the
 * two trees are used.
 */
#include "bpf_map/map_common_def.hpp"
#include "bpf_map/userspace/array_map.hpp"
#include "bpf_map/userspace/fix_hash_map.hpp"
#include "bpf_map/userspace/queue.hpp"
#include "bpf_map/userspace/bloom_filter.hpp"
#include "bpf_map/userspace/lpm_trie_map.hpp"
#include "bpftime_shm_safe.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace std::chrono;
using namespace bpftime;

namespace
{
struct shm_guard {
	std::string name;
	explicit shm_guard(std::string n) : name(std::move(n))
	{
		boost::interprocess::shared_memory_object::remove(name.c_str());
	}
	~shm_guard()
	{
		boost::interprocess::shared_memory_object::remove(name.c_str());
	}
};

constexpr uint32_t N = 20000;
constexpr uint32_t VALUE_SIZE = 64;
constexpr int ITERS = 7;

// Median per-operation nanoseconds over ITERS repetitions.
template <class Fn> double median_ns(Fn &&fn, uint64_t operations)
{
	std::vector<double> runs;
	for (int i = 0; i < ITERS; ++i) {
		auto t0 = steady_clock::now();
		fn();
		auto t1 = steady_clock::now();
		double ns = duration_cast<nanoseconds>(t1 - t0).count();
		runs.push_back(ns / static_cast<double>(operations));
	}
	std::sort(runs.begin(), runs.end());
	return runs[runs.size() / 2];
}
} // namespace

int main()
{
	shm_guard guard("bpftime_map_ab_bench_shm");
	boost::interprocess::managed_shared_memory mem(boost::interprocess::create_only, guard.name.c_str(),
				  static_cast<size_t>(1) << 28);
	shm_init_ctx ctx(mem);

	printf("%-26s %12s\n", "benchmark", "ns/op (median)");

	// Dense array: update + lookup.
	{
		array_map_impl map(mem, VALUE_SIZE, N);
		std::vector<uint8_t> v(VALUE_SIZE, 0xAB);
		double ns = median_ns(
			[&] {
				for (uint32_t i = 0; i < N; ++i) {
					map.elem_update(&i, v.data(), 0);
					(void)map.elem_lookup(&i);
				}
			},
			uint64_t(N) * 2);
		printf("%-26s %12.2f\n", "array update+lookup", ns);
	}

	// Lock-free hash (stable basic_hash_map_impl facade).
	{
		basic_hash_map_impl<false> map(mem, N, sizeof(uint32_t),
					       VALUE_SIZE);
		std::vector<uint8_t> v(VALUE_SIZE, 0xCD);
		double ns = median_ns(
			[&] {
				for (uint32_t i = 0; i < N; ++i) {
					map.elem_update(&i, v.data(), 0);
					(void)map.elem_lookup(&i);
				}
			},
			uint64_t(N) * 2);
		printf("%-26s %12.2f\n", "hash update+lookup", ns);
	}

	// Queue: push + pop cycle.
	{
		queue_stack_map_impl<false> q(mem, VALUE_SIZE, N);
		std::vector<uint8_t> v(VALUE_SIZE, 0xEF);
		std::vector<uint8_t> out(VALUE_SIZE);
		double ns = median_ns(
			[&] {
				for (uint32_t i = 0; i < N; ++i)
					q.map_push_elem(v.data(), 0);
				for (uint32_t i = 0; i < N; ++i)
					(void)q.map_pop_elem(out.data());
			},
			uint64_t(N) * 2);
		printf("%-26s %12.2f\n", "queue push+pop", ns);
	}

	// Bloom filter: update + membership lookup.
	{
		bloom_filter_map_impl bloom(mem, 8, N, 5);
		double ns = median_ns(
			[&] {
				for (uint32_t i = 0; i < N; ++i) {
					bloom.elem_update(&i, nullptr, 0);
					(void)bloom.elem_lookup(&i);
				}
			},
			uint64_t(N) * 2);
		printf("%-26s %12.2f\n", "bloom update+lookup", ns);
	}

	// LPM trie: update + longest-prefix lookup.
	{
		constexpr uint32_t key_size = sizeof(uint32_t) + 8;
		lpm_trie_map_impl trie(ctx, key_size, VALUE_SIZE, N);
		std::vector<uint8_t> key(key_size, 0);
		std::vector<uint8_t> val(VALUE_SIZE, 0x11);
		auto prefix = reinterpret_cast<uint32_t *>(key.data());
		double ns = median_ns(
			[&] {
				for (uint32_t i = 0; i < N; ++i) {
					*prefix = 8;
					key[4] = static_cast<uint8_t>(i & 0xFF);
					trie.elem_update(key.data(), val.data(),
							 0);
					(void)trie.elem_lookup(key.data());
				}
			},
			uint64_t(N) * 2);
		printf("%-26s %12.2f\n", "lpm trie update+lookup", ns);
	}

	return 0;
}
