/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _MAP_COMMON_DEF_HPP
#define _MAP_COMMON_DEF_HPP
#include "spdlog/spdlog.h"
#include <cinttypes>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/vector.hpp>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include <atomic>
#include <chrono>
#include <sched.h>
#include <type_traits>
#endif
#include "platform_utils.hpp"

namespace bpftime
{

using bytes_vec_allocator = boost::interprocess::allocator<
	uint8_t, boost::interprocess::managed_shared_memory::segment_manager>;
using bytes_vec = boost::interprocess::vector<uint8_t, bytes_vec_allocator>;
using uint64_vec_allocator = boost::interprocess::allocator<
	uint64_t, boost::interprocess::managed_shared_memory::segment_manager>;
using uint64_vec = boost::interprocess::vector<uint64_t, uint64_vec_allocator>;

template <class T, class F>
static inline T ensure_on_current_cpu(F &&func)
{
	return func(my_sched_getcpu());
}

template <class T>
static inline T ensure_on_certain_cpu(int cpu, std::function<T()> func)
{
	static thread_local int currcpu = -1;
	if (currcpu == my_sched_getcpu()) {
		return func(currcpu);
	}
	cpu_set_t orig, set;
	CPU_ZERO(&orig);
	CPU_ZERO(&set);
	sched_getaffinity(0, sizeof(orig), &orig);
	CPU_SET(cpu, &set);
	sched_setaffinity(0, sizeof(set), &set);
	T ret = func();
	sched_setaffinity(0, sizeof(orig), &orig);
	return ret;
}

template <>
inline void ensure_on_certain_cpu(int cpu, std::function<void()> func)
{
	cpu_set_t orig, set;
	CPU_ZERO(&orig);
	CPU_ZERO(&set);
	sched_getaffinity(0, sizeof(orig), &orig);
	CPU_SET(cpu, &set);
	sched_setaffinity(0, sizeof(set), &set);
	func();
	sched_setaffinity(0, sizeof(orig), &orig);
}

struct uint32_hasher {
	size_t operator()(uint32_t const &data) const
	{
		return data;
	}
};

static inline bool check_update_flags(uint64_t flags)
{
	// Allow custom bpftime ops in the high 32 bits; validate only low 32
	// bits
	uint64_t base_flags = flags & 0xFFFFFFFFULL;
	if (base_flags != 0 /*BPF_ANY*/ && base_flags != 1 /*BPF_NOEXIST*/ &&
	    base_flags != 2 /*BPF_EXIST*/) {
		errno = EINVAL;
		return false;
	}
	return true;
}
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
// Trivially destructible lock-free .bss cache keyed by per-instance SHM
// token (even >= 2; odd = init in progress), avoiding both static C++ heap
// containers in injected code and cross-process SHM address-reuse aliasing.
struct local_gpu_devptr_cache {
	struct slot {
		std::atomic<uint64_t> token;
		std::atomic<uint64_t> devptr;
	};
	static constexpr size_t CAPACITY = 256;
	slot slots[CAPACITY];

	// Mixing the steady clock into the token keeps tokens distinct across
	// server processes and restarts (the per-process sequence alone would
	// repeat); the low bit stays clear so even tokens mean "ready" and odd
	// tokens mean "initializing".
	static inline std::atomic<uint64_t> seq{ 1 };
	static uint64_t next_token() noexcept
	{
		const uint64_t now = static_cast<uint64_t>(
			std::chrono::steady_clock::now().time_since_epoch().count());
		const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
		return (((now << 16) ^ id) << 1) | 2ULL;
	}
	template <typename InitFn>
	uint64_t get_or_init(uint64_t ready_tok, InitFn &&init_fn)
	{
		if (ready_tok < 2 || (ready_tok & 1ULL) != 0)
			return static_cast<uint64_t>(init_fn());
		const uint64_t busy_tok = ready_tok | 1ULL;
		const size_t start =
			(ready_tok ^ (ready_tok >> 16)) & (CAPACITY - 1);
		for (size_t i = 0; i < CAPACITY; ++i) {
			auto &s = slots[(start + i) & (CAPACITY - 1)];
			uint64_t cur = s.token.load(std::memory_order_acquire);
			if (cur == ready_tok)
				return s.devptr.load(std::memory_order_relaxed);
			// Another thread is initializing this slot. Injected
			// hot paths never spin or block: report unavailable so
			// the caller skips this event and may retry later.
			if (cur == busy_tok)
				return 0;
			if (cur == 0) {
				if (!s.token.compare_exchange_strong(
					    cur, busy_tok,
					    std::memory_order_acq_rel,
					    std::memory_order_acquire)) {
					if (cur == ready_tok)
						return s.devptr.load(
							std::memory_order_relaxed);
					if (cur == busy_tok)
						return 0;
					continue;
				}
				uint64_t ptr = static_cast<uint64_t>(init_fn());
				if (ptr == 0) {
					s.token.store(0,
						      std::memory_order_release);
					return 0;
				}
				s.devptr.store(ptr, std::memory_order_relaxed);
				s.token.store(ready_tok,
					      std::memory_order_release);
				return ptr;
			}
		}
		// Fixed-capacity table exhausted: fail non-blockingly instead
		// of re-running the initializer uncached on every lookup.
		return 0;
	}
};
inline local_gpu_devptr_cache g_local_gpu_devptr_cache{};
static_assert(std::is_trivially_destructible_v<local_gpu_devptr_cache>);
#endif
// Allocation-free per-thread scratch for kernel map lookups that copy the
// value out by syscall. Fixed .bss pool: no heap, pthread key, or TLS
// destructor. Overflow threads share a lane; zero/oversized -> nullptr.
template <typename Tag> class bpf_lookup_scratch_pool {
    public:
	static constexpr std::size_t slot_count = 8;
	static constexpr std::size_t slot_capacity = 4096;
	static constexpr std::size_t lane_count = 32;
	static void *acquire(std::size_t value_size) noexcept
	{
		if (value_size == 0 || value_size > slot_capacity)
			return nullptr;
		thread_local uint32_t lane = 0, cursor = 0;
		if (lane == 0)
			lane = 1 + (next_lane_.fetch_add(
					    1, std::memory_order_relaxed) &
				    (lane_count - 1));
		return pool_[(lane - 1) * slot_count +
			     (cursor++ & (slot_count - 1))].data();
	}
    private:
	inline static std::atomic<uint32_t> next_lane_{ 0 };
	inline static std::array<std::array<uint8_t, slot_capacity>,
				 lane_count * slot_count> pool_{};
};
} // namespace bpftime

#endif
