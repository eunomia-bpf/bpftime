/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_HASH_MAP_HPP
#define _BPFTIME_KERNEL_HASH_MAP_HPP
#include <array>
#include <boost/container_hash/hash_fwd.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <boost/unordered/unordered_map.hpp>
#include <boost/functional/hash.hpp>
#include <bpf_map/map_common_def.hpp>
namespace bpftime
{

using namespace boost::interprocess;

// Rotating per-thread scratch buffers for kernel hash-map lookups.
//
// The syscall bridge copies the kernel value into userspace instead of
// returning the kernel's in-place pointer, so the caller needs a stable
// destination buffer. A single shared buffer gets overwritten by every
// successive lookup on the same thread and by concurrent lookups on other
// threads, invalidating pointers that eBPF programs still hold.
//
// Storage layout follows DECISIONS.md 2026-11-27 (#984): the actual
// scratch bytes live in a process-wide .bss pool, while each thread owns
// only a four-byte thread_local group index. Static TLS therefore grows by
// four bytes (well inside glibc's late-dlopen surplus and the 512-byte
// decision window) instead of the ~98 KiB a thread_local byte array would
// cost. The pool is fixed-size and trivially destructible: no malloc on
// the lookup path and no TLS destructor.
//
// Thread groups wrap at thread_group_count; threads beyond that count
// reuse a group's buffer pool. Each thread keeps its own rotation cursor
// in thread_local storage (one extra byte of static TLS), so two threads
// sharing a group never race on a shared counter. They can still land on
// the same pool slot by coincidence, which is the documented overflow
// aliasing contract rather than a deterministic data race. Values larger
// than slot_capacity cannot fit a fixed static region without overrunning
// it, so acquire() returns nullptr and the owning map impl serves them
// from a per-map buffer sized exactly to the kernel value size at init.
class kernel_hash_lookup_slots {
    public:
	static constexpr std::size_t slot_count = 8;
	static constexpr std::size_t slot_capacity = 4096;
	static constexpr std::size_t thread_group_count = 32;

	void *acquire(std::size_t value_size)
	{
		if (value_size > slot_capacity)
			return nullptr; // caller routes to its per-map oversized buffer
		const uint32_t group = thread_group();
		thread_local uint8_t cursor = 0;
		void *slot = pool[group][cursor].data();
		cursor = static_cast<uint8_t>((cursor + 1) % slot_count);
		return slot;
	}

    private:
	static uint32_t thread_group()
	{
		thread_local const uint32_t group =
			next_group.fetch_add(1, std::memory_order_relaxed) %
			thread_group_count;
		return group;
	}

	inline static std::atomic<uint32_t> next_group{ 0 };
	// .bss, not TLS: 32 groups x 8 slots x 4 KiB = 1 MiB process-wide.
	inline static std::array<
		std::array<std::array<uint8_t, slot_capacity>, slot_count>,
		thread_group_count>
		pool{};
	// no shared cursor array: each thread owns its cursor in TLS
};

// The holder carries no per-instance buffers; only a four-byte
// thread_local group index touches static TLS, keeping the agent inside
// the static-TLS surplus that a late dlopen() relies on (DECISIONS #984).
static_assert(std::is_trivially_destructible_v<kernel_hash_lookup_slots>,
	      "kernel hash lookup slot pool must not register a TLS destructor");
class hash_map_kernel_user_impl {

	uint32_t _key_size;
	uint32_t _value_size;

	int kernel_map_id = -1;
	int map_fd = -1;

	// Per-map exact-size scratch for values larger than the fixed slot
	// capacity. Allocated once in init_map_fd() from the kernel-reported
	// value size, so a lookup can never write past it. Empty for the common
	// case where values fit the rotating .bss pool.
	bytes_vec oversized_value;

	void init_map_fd();

    public:
	const static bool should_lock = false;
	hash_map_kernel_user_impl(managed_shared_memory &memory, int km_id);
	~hash_map_kernel_user_impl();

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);
};
} // namespace bpftime

#endif // _BPFTIME_KERNEL_HASH_MAP_HPP
