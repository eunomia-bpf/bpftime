/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _FIX_HASHMAP_HPP
#define _FIX_HASHMAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <robust_shm_mutex.hpp>
#include <algorithm>
#include <cerrno>
#include <cstdint>

namespace bpftime
{

// Word-at-a-time SplitMix64 hashing and bucket sizing, now served by the
// no_std Rust core. Kept as a thin class so existing call sites (GPU map,
// size accounting, unit tests) compile unchanged.
class bpftime_hasher {
    public:
	static inline size_t next_prime(size_t n)
	{
		return bpftime_rs_hash_next_prime(n);
	}
	static inline size_t next_pow2(size_t n) noexcept
	{
		return bpftime_rs_hash_next_pow2(n);
	}
	static inline size_t hash_func(const void *key,
				       size_t key_size) noexcept
	{
		return static_cast<size_t>(
			bpftime_rs_hash_hash(key, key_size));
	}
};

// Preallocated hash policy for HASH and LRU_HASH. All slot/bucket/eviction
// state lives in one Rust-owned SHM byte region; this C++ shell only owns the
// 64-way striped robust recovering mutexes and forwards every operation to
// the `bpftime_runtime_rs` C ABI. Lookups stay lock-free; writes take the stripe
// of their bucket, exactly as the previous implementation did.
template <bool Lru> class basic_bpftime_hash_map {
    public:
	static constexpr size_t NUM_LOCK_STRIPES = 64;

    private:
	size_t _key_size, _value_size, _num_buckets, _max_element_count;
	// One-store publish/unlink: a dead writer leaves chains intact, so the
	// recovering mutex lets the next locker continue.
	mutable robust_shm_recovering_mutex _stripes[NUM_LOCK_STRIPES];
	bytes_vec data_buffer;

	void *base() const noexcept
	{
		return const_cast<uint8_t *>(data_buffer.data());
	}

    public:
	basic_bpftime_hash_map(boost::interprocess::managed_shared_memory &memory,
			       size_t num_buckets, size_t key_size,
			       size_t value_size)
		: _key_size(key_size), _value_size(value_size),
		  _num_buckets(bpftime_hasher::next_pow2(num_buckets)),
		  _max_element_count(num_buckets),
		  data_buffer(memory.get_segment_manager())
	{
		const size_t need = bpftime_rs_hash_required_size(
			num_buckets, key_size, value_size, Lru ? 1u : 0u);
		data_buffer.resize(need, 0);
		bpftime_rs_hash_init(data_buffer.data(), need, num_buckets,
				     key_size, value_size, Lru ? 1u : 0u);
	}

	size_t get_key_size() const noexcept { return _key_size; }
	size_t get_value_size() const noexcept { return _value_size; }
	size_t get_num_buckets() const noexcept { return _num_buckets; }
	size_t get_max_element_count() const noexcept
	{
		return _max_element_count;
	}

	void *get_key(size_t i) const noexcept
	{
		return bpftime_rs_hash_slot_key(base(), static_cast<uint32_t>(i));
	}
	void *get_value(size_t i) const noexcept
	{
		return bpftime_rs_hash_slot_value(base(),
						  static_cast<uint32_t>(i));
	}

	void *elem_lookup(const void *key, bool mark_used = false) const noexcept
	{
		if (key == nullptr)
			return nullptr;
		return bpftime_rs_hash_lookup_ptr(base(), key,
						  mark_used ? 1u : 0u);
	}
	bool elem_lookup_copy(const void *key, void *value_out) const noexcept
	{
		return key != nullptr &&
		       bpftime_rs_hash_lookup_copy(base(), key, value_out) == 1;
	}

    private:
	long locked_upsert(const void *key, const void *value, uint64_t flags,
			   bool blocking, size_t slice_offset,
			   size_t slice_size)
	{
		if (key == nullptr || value == nullptr)
			return -EINVAL;
		const size_t b = bpftime_hasher::hash_func(key, _key_size) &
				 (_num_buckets - 1);
		return with_robust_shm_lock(
			true, blocking, _stripes[b % NUM_LOCK_STRIPES],
			[&]() -> long {
				return bpftime_rs_hash_upsert(
					base(), key, value, flags, slice_offset,
					slice_size);
			},
			"bpftime_hash_map");
	}

	long locked_erase(const void *key, void *value_out, bool blocking,
			  size_t copy_bytes)
	{
		if (key == nullptr)
			return -ENOENT;
		const size_t b = bpftime_hasher::hash_func(key, _key_size) &
				 (_num_buckets - 1);
		return with_robust_shm_lock(
			true, blocking, _stripes[b % NUM_LOCK_STRIPES],
			[&]() -> long {
				return bpftime_rs_hash_erase(base(), key,
							     value_out,
							     copy_bytes);
			},
			"bpftime_hash_map");
	}

    public:
	long upsert(const void *key, const void *value, uint64_t flags,
		    bool blocking, size_t slice_offset, size_t slice_size)
	{
		if constexpr (!Lru)
			return locked_upsert(key, value, flags, blocking,
					    slice_offset, slice_size);
		// Release the inserter stripe before acquiring an eviction
		// stripe; the Rust core picks the victim and its stripe.
		for (unsigned attempt = 0;; ++attempt) {
			long result = locked_upsert(key, value, flags,
						    blocking, slice_offset,
						    slice_size);
			if (result != -E2BIG)
				return result;
			if (!blocking && attempt == 3)
				return -ENOMEM;
			bpftime_rs_evict_victim victim{};
			long evict_rc = bpftime_rs_hash_evict_prepare(
				base(), &victim);
			if (evict_rc < 0 && evict_rc != -EAGAIN)
				return evict_rc;
			if (evict_rc == 0) {
				with_robust_shm_lock(
					true, blocking,
					_stripes[victim.stripe], [&]() -> long {
						return bpftime_rs_hash_evict_commit(
							base(), victim.victim,
							victim.generation,
							victim.bucket);
					},
					"bpftime_hash_map_lru");
			}
		}
	}

	long erase(const void *key, void *value_out, bool blocking,
		   size_t copy_bytes = 0)
	{
		return locked_erase(key, value_out, blocking, copy_bytes);
	}

	int map_get_next_key(const void *key, void *next_key) const noexcept
	{
		if (next_key == nullptr)
			return -EINVAL;
		uint8_t buf[256];
		return bpftime_rs_hash_get_next_key(base(), key, next_key,
						    buf, sizeof(buf));
	}

	bool elem_update(const void *k, const void *v)
	{
		return upsert(k, v, bpf_map_flags::BPF_ANY, true, 0, _value_size) == 0;
	}
	bool elem_delete(const void *k)
	{
		return erase(k, nullptr, true) == 0;
	}
	size_t get_elem_count() const noexcept
	{
		return static_cast<size_t>(bpftime_rs_hash_count(base()));
	}
};

using bpftime_hash_map = basic_bpftime_hash_map<false>;

// Fixed-slot hash map facade for BPF_MAP_TYPE_HASH (Lru=false) and
// BPF_MAP_TYPE_LRU_HASH (Lru=true). should_lock stays false: lookups are
// lock-free and writes take the internal striped recovering mutexes.
template <bool Lru> class basic_hash_map_impl {
	basic_bpftime_hash_map<Lru> map_impl;
	uint32_t _value_size;

    public:
	const static bool should_lock = false;
	basic_hash_map_impl(boost::interprocess::managed_shared_memory &memory,
			    size_t num_buckets, size_t key_size,
			    size_t value_size)
		: map_impl(memory, num_buckets, key_size, value_size),
		  _value_size(value_size)
	{
	}

	void *elem_lookup(const void *key)
	{
		return map_impl.elem_lookup(key, Lru);
	}

	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true)
	{
		if (flags != bpf_map_flags::BPF_ANY && flags != bpf_map_flags::BPF_EXIST &&
		    flags != bpf_map_flags::BPF_NOEXIST)
			return -EINVAL;
		return map_impl.upsert(key, value, flags, from_syscall, 0,
				       _value_size);
	}

	long elem_delete(const void *key, bool from_syscall = true)
	{
		return map_impl.erase(key, nullptr, from_syscall);
	}

	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false)
	{
		if (value_out == nullptr)
			return -EINVAL;
		return static_cast<int>(
			map_impl.erase(key, value_out, from_syscall));
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return map_impl.map_get_next_key(key, next_key);
	}

	uint32_t get_value_size() const { return _value_size; }
};

using hash_map_impl = basic_hash_map_impl<false>;
using lru_hash_map_impl = basic_hash_map_impl<true>;

// Per-CPU hash for BPF_MAP_TYPE_PERCPU_HASH and BPF_MAP_TYPE_LRU_PERCPU_HASH.
// It is the same fixed-slot core with one concatenated value block per map
// entry: each CPU owns an 8-byte aligned slice of that block, so helper
// updates write a single slice while syscall updates write all CPU slices.
template <bool Lru> class basic_per_cpu_hash_map_impl {
	basic_bpftime_hash_map<Lru> impl;
	uint32_t value_size;
	int ncpu;
	int slot_count;
	uint32_t stride() const { return (value_size + 7U) & ~7U; }

    public:
	const static bool should_lock = false;

	basic_per_cpu_hash_map_impl(boost::interprocess::managed_shared_memory &memory,
				    uint32_t key_size, uint32_t value_size,
				    uint32_t max_entries)
		: basic_per_cpu_hash_map_impl(
			  memory, key_size, value_size, max_entries,
			  bpftime_possible_cpus(), bpftime_vcpu_slot_count())
	{
	}

	basic_per_cpu_hash_map_impl(boost::interprocess::managed_shared_memory &memory,
				    uint32_t key_size, uint32_t value_size,
				    uint32_t max_entries, int ncpu,
				    int slots = 0)
		: impl(memory, max_entries, key_size,
		       size_t((value_size + 7U) & ~7U) *
			       size_t(std::max(1, slots > ncpu ? slots :
							 ncpu))),
		  value_size(value_size), ncpu(std::max(1, ncpu)),
		  slot_count(std::max(1, slots > ncpu ? slots : ncpu))
	{
	}

	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		int cpu = my_sched_getcpu();
		if (key == nullptr) {
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		if (cpu < 0 || cpu >= slot_count) {
			if (err_out)
				*err_out = -EINVAL;
			return nullptr;
		}
		void *base = impl.elem_lookup(key, true);
		if (base == nullptr) {
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		return static_cast<uint8_t *>(base) +
		       size_t(stride()) * cpu;
	}

	void *elem_lookup_on_cpu(const void *key, uint32_t cpu)
	{
		if (key == nullptr || cpu >= static_cast<uint32_t>(ncpu))
			return nullptr;
		void *base = impl.elem_lookup(key, true);
		if (base == nullptr)
			return nullptr;
		return static_cast<uint8_t *>(base) +
		       size_t(stride()) * cpu;
	}

	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		if (!check_update_flags(flags))
			return -EINVAL;
		flags &= 0xFFFFFFFFULL;
		int cpu = my_sched_getcpu();
		if (cpu < 0 || cpu >= slot_count)
			return -EINVAL;
		return impl.upsert(key, value, flags, false,
				   size_t(cpu) * stride(), value_size);
	}

	long elem_delete(const void *key)
	{
		return impl.erase(key, nullptr, false);
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return impl.map_get_next_key(key, next_key);
	}

	void *elem_lookup_userspace(const void *key)
	{
		return impl.elem_lookup(key);
	}

	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags)
	{
		if (!check_update_flags(flags))
			return -EINVAL;
		flags &= 0xFFFFFFFFULL;
		return impl.upsert(key, value, flags, true, 0,
				   size_t(stride()) * ncpu);
	}

	long elem_delete_userspace(const void *key)
	{
		return impl.erase(key, nullptr, true);
	}

	long lookup_and_delete_userspace(const void *key, void *value,
					 bool from_syscall = true)
	{
		if (value == nullptr)
			return -EINVAL;
		// Clamp the copy to ncpu when slots exceed ncpu.
		return impl.erase(key, value, from_syscall,
				  size_t(stride()) * ncpu);
	}

	uint32_t get_value_size() const { return value_size; }
	int getncpu() const { return ncpu; }
};

using per_cpu_hash_map_impl = basic_per_cpu_hash_map_impl<false>;
using lru_per_cpu_hash_map_impl = basic_per_cpu_hash_map_impl<true>;

} // namespace bpftime
#endif
