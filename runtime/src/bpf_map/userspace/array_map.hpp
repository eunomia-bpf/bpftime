/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _ARRAY_MAP_HPP
#define _ARRAY_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <cstdint>

namespace bpftime
{

// Dense preallocated shared-memory slots for every array-like map type.
// The kind picks semantics; per-cpu kinds use 8-byte strides matching the
// bpf syscall layout. All variants keep should_lock = false.
enum class array_map_kind : uint8_t {
	PLAIN,
	PER_CPU,
	PERF_EVENT,
	PROG_ARRAY,
	MAP_OF_MAPS,
};

class array_map_impl {
	bytes_vec data;
	uint32_t _value_size = 0;
	uint32_t _max_entries = 0;
	uint32_t ncpu = 0;
	uint32_t slot_count = 0;
	array_map_kind kind;

	uint32_t stride() const
	{
		return (_value_size + 7U) & ~7U;
	}
	uint8_t *slot(uint32_t index)
	{
		return data.data() + size_t(index) * _value_size;
	}
	uint8_t *per_cpu_slot(uint32_t index, uint32_t cpu)
	{
		return data.data() +
		       (size_t(index) * slot_count + cpu) * stride();
	}
	// Rare fd-backed/per-cpu kinds; out of line so the PLAIN hot path stays
	// a leaf-sized function.
	void *elem_lookup_slow(const void *key, int *err_out);

    public:
	const static bool should_lock = false;
	// BPF_MAP_TYPE_ARRAY
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries);
	// BPF_MAP_TYPE_PERCPU_ARRAY
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries,
		       uint32_t ncpu, uint32_t slot_count = 0);
	// 4-byte fd/id slots: PERF_EVENT_ARRAY, PROG_ARRAY, ARRAY_OF_MAPS.
	array_map_impl(array_map_kind kind,
		       boost::interprocess::managed_shared_memory &memory,
		       uint32_t max_entries);

	void *elem_lookup(const void *key, int *err_out = nullptr);
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu);
	void *elem_lookup_userspace(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	void *get_raw_data() const;
	int getncpu() const
	{
		return ncpu;
	}

	// Prog-array inspection used by the tailcall chain validator.
	static constexpr int32_t INVALID_ENTRY = -1;
	static constexpr bool is_userspace_prog_fd_entry(int32_t v) noexcept
	{
		return v < INVALID_ENTRY;
	}
	static constexpr int decode_userspace_prog_fd(int32_t v) noexcept
	{
		return -v - 2;
	}
	static constexpr int encode_userspace_prog_fd(int fd) noexcept
	{
		return -fd - 2;
	}
	size_t prog_entry_count() const
	{
		return _max_entries;
	}
	int32_t prog_entry_at(size_t index) const
	{
		return *reinterpret_cast<const int32_t *>(
			data.data() + index * sizeof(int32_t));
	}
};

} // namespace bpftime
#endif
