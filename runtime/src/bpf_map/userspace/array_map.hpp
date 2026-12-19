/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _ARRAY_MAP_HPP
#define _ARRAY_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <bpf_map/userspace/flat_array_table.hpp>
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

// Thin BPF-map adapter over flat_array_table: it owns the kind dispatch,
// key bounds, prog-fd encoding and update-flag semantics, while the table
// owns the shared-memory slot layout.
class array_map_impl {
	flat_array_table table;
	array_map_kind kind;

	// Rare fd-backed/per-cpu kinds; out of line so the PLAIN hot path
	// stays a leaf-sized function.
	void *elem_lookup_slow(const void *key, int *err_out);

    public:
	const static bool should_lock = false;
	// BPF_MAP_TYPE_ARRAY
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries)
		: table(memory, value_size, max_entries),
		  kind(array_map_kind::PLAIN)
	{
	}
	// BPF_MAP_TYPE_PERCPU_ARRAY
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries,
		       uint32_t ncpu, uint32_t slot_count = 0)
		: table(memory, value_size, max_entries, ncpu, slot_count),
		  kind(array_map_kind::PER_CPU)
	{
	}
	// 4-byte fd/id slots: PERF_EVENT_ARRAY, PROG_ARRAY, ARRAY_OF_MAPS.
	array_map_impl(array_map_kind k,
		       boost::interprocess::managed_shared_memory &memory,
		       uint32_t max_entries)
		: table(memory, max_entries,
			k == array_map_kind::MAP_OF_MAPS ? 0 : INVALID_ENTRY),
		  kind(k)
	{
	}

	void *elem_lookup(const void *key, int *err_out = nullptr);
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu);
	void *elem_lookup_userspace(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	void *get_raw_data() const
	{
		return const_cast<void *>(table.raw_data());
	}
	int getncpu() const
	{
		return table.ncpu();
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
		return table.max_entries();
	}
	int32_t prog_entry_at(size_t index) const
	{
		return table.read_id(static_cast<uint32_t>(index));
	}
};

} // namespace bpftime
#endif
