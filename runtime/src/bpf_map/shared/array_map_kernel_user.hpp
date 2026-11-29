/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_ARRAY_MAP_HPP
#define _BPFTIME_KERNEL_ARRAY_MAP_HPP
#include <array>
#include <atomic>
#include <bpf_map/map_common_def.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
namespace bpftime
{

// Rotating per-thread scratch buffers in .bss for non-mmapable kernel array
// lookups. Static TLS grows by 5 bytes (4-byte group index + 1-byte cursor),
// staying inside glibc's late-dlopen static-TLS budget (DECISIONS.md #984)
// with zero lookup-path heap allocations and zero TLS destructors.
class kernel_array_lookup_slots {
    public:
	static constexpr std::size_t slot_count = 8;
	static constexpr std::size_t slot_capacity = 4096;
	static constexpr std::size_t thread_group_count = 32;

	static void *acquire(std::size_t value_size) noexcept
	{
		if (value_size == 0 || value_size > slot_capacity)
			return nullptr;
		const uint32_t group = thread_group();
		thread_local uint8_t cursor = 0;
		void *slot = pool_[group][cursor].data();
		cursor = static_cast<uint8_t>((cursor + 1) % slot_count);
		return slot;
	}

    private:
	static uint32_t thread_group() noexcept
	{
		thread_local const uint32_t group =
			next_group_.fetch_add(1, std::memory_order_relaxed) %
			thread_group_count;
		return group;
	}

	inline static std::atomic<uint32_t> next_group_{ 0 };
	inline static std::array<
		std::array<std::array<uint8_t, slot_capacity>, slot_count>,
		thread_group_count>
		pool_{};
	static_assert(std::is_trivially_destructible_v<decltype(pool_)>);
};

// implementation of array map
class array_map_kernel_user_impl {
	bytes_vec value_data;
	uint32_t _value_size;
	uint32_t _max_entries;
	int map_fd = -1;
	int kernel_map_id = -1;
	bool has_kernel_map = false;

	void *mmap_ptr;

	bool init_map_fd();

    public:
	const static bool should_lock = false;
	array_map_kernel_user_impl(
		boost::interprocess::managed_shared_memory &memory, int km_id,
		uint32_t value_size, uint32_t max_entries);
	~array_map_kernel_user_impl();

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	void *get_raw_data() const;
};

} // namespace bpftime

#endif // _BPFTIME_ARRAY_MAP_HPP
