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

extern "C" int bpftime_is_prog_fd(int fd);
extern "C" void bpftime_bump_async_prog_array_gen(void);
#if defined(__linux__) && !defined(__x86_64__) && !defined(__aarch64__)
extern "C" long bpftime_raw_bpf_syscall(long, void *, unsigned long);
#endif

namespace bpftime
{

// Dense preallocated shared-memory slots for every array-like map type. The
// kind picks semantics; per-cpu kinds use 8-byte strides (bpf syscall layout).
// All variants keep should_lock = false.
enum class array_map_kind : uint8_t {
	PLAIN, PER_CPU, PERF_EVENT, PROG_ARRAY, MAP_OF_MAPS,
};

// Flat preallocated storage plus one-line scalar calls into the no_std Rust
// core, which owns kind dispatch, key bounds, prog-fd encoding, flag checks,
// slot math and the cross-process atomics; this class only owns the bytes.
class array_map_impl {
	bytes_vec data;
	array_map_kind kind;
	uint32_t _value_size = 0, _max_entries = 0, _ncpu = 0, _slot_count = 0;

#if defined(__linux__) && !defined(__x86_64__) && !defined(__aarch64__)
	static constexpr auto native_bpf_syscall = bpftime_raw_bpf_syscall;
#else
	static constexpr auto native_bpf_syscall = nullptr;
#endif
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
	// 4-byte fd/id slots (PERF_EVENT_ARRAY, PROG_ARRAY, ARRAY_OF_MAPS);
	// prefilled with 0 for an empty map-of-maps, -1 otherwise.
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

	// Only PER_CPU needs the vCPU lease (a real getcpu outside BPF exec),
	// and only PROG_ARRAY needs the per-thread fd result slot, so the hot
	// PLAIN path pays neither cost.
	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		thread_local int32_t fd_scratch = 0;
		const int cpu = kind == array_map_kind::PER_CPU ? my_sched_getcpu() : 0;
		int32_t *s = kind == array_map_kind::PROG_ARRAY ? &fd_scratch : nullptr;
		return bpftime_runtime_rs_array_elem_lookup(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, cpu, s, err_out, bpftime_is_prog_fd, native_bpf_syscall);
	}
	void *elem_lookup_on_cpu(const void *key, uint32_t cpu) { return bpftime_runtime_rs_array_elem_lookup_on_cpu(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, cpu); }
	void *elem_lookup_userspace(const void *key) { return bpftime_runtime_rs_array_elem_lookup_userspace(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key); }
	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		const int cpu = kind == array_map_kind::PER_CPU ? my_sched_getcpu() : 0;
		return bpftime_runtime_rs_array_elem_update(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, value, flags, cpu, bpftime_is_prog_fd, bpftime_bump_async_prog_array_gen, native_bpf_syscall);
	}
	long elem_update_userspace(const void *key, const void *value, uint64_t flags) { return bpftime_runtime_rs_array_elem_update_userspace(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, value, flags); }
	long elem_delete(const void *key) { return bpftime_runtime_rs_array_elem_delete(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, bpftime_bump_async_prog_array_gen); }
	int map_get_next_key(const void *key, void *next_key) { return (int)bpftime_runtime_rs_array_next_key(data.data(), static_cast<uint32_t>(kind), _value_size, _max_entries, _ncpu, _slot_count, key, next_key); }
	void *get_raw_data() const { return const_cast<void *>(static_cast<const void *>(data.data())); }
	int getncpu() const { return _ncpu; }

	// Prog-array inspection used by the tailcall chain validator.
	static constexpr int32_t INVALID_ENTRY = -1;
	static constexpr bool is_userspace_prog_fd_entry(int32_t v) noexcept { return v < INVALID_ENTRY; }
	static constexpr int decode_userspace_prog_fd(int32_t v) noexcept { return -v - 2; }
	static constexpr int encode_userspace_prog_fd(int fd) noexcept { return -fd - 2; }
	size_t prog_entry_count() const { return _max_entries; }
	int32_t prog_entry_at(size_t i) const { return *reinterpret_cast<const int32_t *>(data.data() + i * 4); }
};

} // namespace bpftime
#endif
