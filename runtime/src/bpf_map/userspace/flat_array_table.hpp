/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_FLAT_ARRAY_TABLE_HPP
#define BPFTIME_FLAT_ARRAY_TABLE_HPP
#include <bpf_map/map_common_def.hpp>
#include <algorithm>
#include <cstdint>

namespace bpftime
{

// Standalone dense preallocated slot table shared by every array-like BPF
// map (plain and per-cpu arrays, perf-event/prog arrays and map-of-maps).
// Storage is one contiguous shared-memory bytes_vec: plain and 4-byte id
// variants use one value-sized slot per index; per-cpu variants reserve
// slot_count 8-byte-strided slices per index, matching the bpf syscall
// layout. The table holds no BPF semantics — the map adapters own key
// validation, fd encoding and update flags.
class flat_array_table {
	bytes_vec data;
	uint32_t _value_size = 0;
	uint32_t _max_entries = 0;
	uint32_t _ncpu = 0;
	uint32_t _slot_count = 0;

    public:
	// Plain table: one value-sized slot per index.
	flat_array_table(boost::interprocess::managed_shared_memory &memory,
			 uint32_t value_size, uint32_t max_entries)
		: data(size_t(value_size) * max_entries,
		       memory.get_segment_manager()),
		  _value_size(value_size), _max_entries(max_entries)
	{
	}

	// Per-cpu table: slot_count 8-byte-strided slices per index.
	flat_array_table(boost::interprocess::managed_shared_memory &memory,
			 uint32_t value_size, uint32_t max_entries,
			 uint32_t ncpu, uint32_t slot_count = 0)
		: data(memory.get_segment_manager()), _value_size(value_size),
		  _max_entries(max_entries), _ncpu(ncpu),
		  _slot_count(slot_count > ncpu ? slot_count : ncpu)
	{
		data.resize(size_t(_max_entries) * _slot_count * stride());
	}

	// Fixed 4-byte id/fd table; every slot is prefilled (0 for empty
	// map-of-maps entries, -1 for the perf-event/prog invalid marker).
	flat_array_table(boost::interprocess::managed_shared_memory &memory,
			 uint32_t max_entries, int32_t fill)
		: data(size_t(max_entries) * sizeof(int32_t),
		       memory.get_segment_manager()),
		  _value_size(sizeof(int32_t)), _max_entries(max_entries)
	{
		std::fill(reinterpret_cast<int32_t *>(data.data()),
			  reinterpret_cast<int32_t *>(data.data() +
						     data.size()),
			  fill);
	}

	uint32_t value_size() const
	{
		return _value_size;
	}
	uint32_t max_entries() const
	{
		return _max_entries;
	}
	uint32_t ncpu() const
	{
		return _ncpu;
	}
	uint32_t slot_count() const
	{
		return _slot_count;
	}
	// Per-CPU values are 8-byte aligned, the layout the bpf syscall uses.
	uint32_t stride() const
	{
		return (_value_size + 7U) & ~7U;
	}

	uint8_t *slot(uint32_t index)
	{
		return data.data() + size_t(index) * _value_size;
	}
	const uint8_t *slot(uint32_t index) const
	{
		return data.data() + size_t(index) * _value_size;
	}
	uint8_t *per_cpu_slot(uint32_t index, uint32_t cpu)
	{
		return data.data() +
		       (size_t(index) * _slot_count + cpu) * stride();
	}

	const void *raw_data() const
	{
		return data.data();
	}

	int32_t read_id(uint32_t index) const
	{
		return *reinterpret_cast<const int32_t *>(slot(index));
	}
	void write_id(uint32_t index, int32_t value)
	{
		*reinterpret_cast<int32_t *>(slot(index)) = value;
	}
};

} // namespace bpftime

#endif // BPFTIME_FLAT_ARRAY_TABLE_HPP
