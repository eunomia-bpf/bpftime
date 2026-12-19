/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _ARRAY_MAP_HPP
#define _ARRAY_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <algorithm>
#include <cstdint>

namespace bpftime
{

// Dense preallocated shared-memory slots for every array-like map type. The
// kind picks semantics; per-cpu kinds use 8-byte strides matching the bpf
// syscall layout. All variants keep should_lock = false.
enum class array_map_kind : uint8_t {
	PLAIN,
	PER_CPU,
	PERF_EVENT,
	PROG_ARRAY,
	MAP_OF_MAPS,
};

// Thin BPF-map adapter over the panic-free no_std Rust core. It owns the
// preallocated bytes_vec plus kind dispatch, key bounds, prog-fd encoding and
// update-flag semantics; the Rust functions own the slot math, bounds checks
// and cross-process atomics over the contiguous storage.
class array_map_impl {
	bytes_vec data;
	array_map_kind kind;
	uint32_t _value_size = 0, _max_entries = 0, _ncpu = 0, _slot_count = 0;

	// Rare fd-backed/per-cpu kinds; out of line so the PLAIN hot path
	// stays a leaf-sized function.
	void *elem_lookup_slow(const void *key, int *err_out);
	// Per-CPU values are 8-byte aligned, the layout the bpf syscall uses.
	uint32_t stride() const { return (_value_size + 7U) & ~7U; }

    public:
	const static bool should_lock = false;
	// BPF_MAP_TYPE_ARRAY: one value-sized slot per index.
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries)
		: data(size_t(value_size) * max_entries,
		       memory.get_segment_manager()),
		  kind(array_map_kind::PLAIN), _value_size(value_size),
		  _max_entries(max_entries)
	{
	}
	// BPF_MAP_TYPE_PERCPU_ARRAY: slot_count 8-byte-strided slices.
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries,
		       uint32_t ncpu, uint32_t slot_count = 0)
		: data(memory.get_segment_manager()),
		  kind(array_map_kind::PER_CPU), _value_size(value_size),
		  _max_entries(max_entries), _ncpu(ncpu),
		  _slot_count(slot_count > ncpu ? slot_count : ncpu)
	{
		data.resize(size_t(_max_entries) * _slot_count * stride());
	}
	// 4-byte fd/id slots: PERF_EVENT_ARRAY, PROG_ARRAY, ARRAY_OF_MAPS.
	// Every slot is prefilled (0 for empty map-of-maps, -1 otherwise).
	array_map_impl(array_map_kind k,
		       boost::interprocess::managed_shared_memory &memory,
		       uint32_t max_entries)
		: data(size_t(max_entries) * sizeof(int32_t),
		       memory.get_segment_manager()),
		  kind(k), _value_size(sizeof(int32_t)),
		  _max_entries(max_entries)
	{
		std::fill(reinterpret_cast<int32_t *>(data.data()),
			  reinterpret_cast<int32_t *>(data.data() + data.size()),
			  k == array_map_kind::MAP_OF_MAPS ? 0 : INVALID_ENTRY);
	}

	void *elem_lookup(const void *key, int *err_out = nullptr);
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu);
	void *elem_lookup_userspace(const void *key);
	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags);
	long elem_delete(const void *key);

	// Dense array key iteration: an out-of-range key restarts at 0, only
	// the last index reports -ENOENT, and empty slots are still visited.
	int map_get_next_key(const void *key, void *next_key)
	{
		uint32_t index = key ? *(const uint32_t *)key : UINT32_MAX;
		auto *out = (uint32_t *)next_key;
		if (index >= _max_entries) {
			*out = 0;
			return 0;
		}
		if (index == _max_entries - 1)
			return -ENOENT;
		*out = index + 1;
		return 0;
	}

	void *get_raw_data() const
	{
		return const_cast<void *>(static_cast<const void *>(data.data()));
	}
	int getncpu() const { return _ncpu; }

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
	size_t prog_entry_count() const { return _max_entries; }
	int32_t prog_entry_at(size_t index) const
	{
		return *reinterpret_cast<const int32_t *>(
			data.data() + index * sizeof(int32_t));
	}
};

} // namespace bpftime
#endif
