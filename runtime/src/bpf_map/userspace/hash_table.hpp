#pragma once
#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <robust_shm_mutex.hpp>
#include <cerrno>
#include <linux/bpf.h>
namespace bpftime {
class bpftime_hasher {
    public:
	static inline size_t next_pow2(size_t n) noexcept { return bpftime_rs_hash_next_pow2(n); }
	static inline size_t hash_func(const void *key,
				       size_t key_size) noexcept { return static_cast<size_t>(
			bpftime_rs_hash_hash(key, key_size)); }
};

// Preallocated hash policy for HASH and LRU_HASH. All slot/bucket/eviction
// state lives in one Rust-owned SHM byte region; this C++ shell only owns the
// 64-way striped robust recovering mutexes and forwards every operation to
// the `bpftime_runtime_rs` C ABI. Lookups stay lock-free; writes take the stripe
// of their bucket, exactly as the previous implementation did.
template <bool Lru> class basic_hash_table {
    public:
	static constexpr size_t NUM_LOCK_STRIPES = 64;

    private:
	size_t _key_size, _value_size, _num_buckets;
	// One-store publish/unlink: a dead writer leaves chains intact, so the
	// recovering mutex lets the next locker continue.
	mutable robust_shm_recovering_mutex _stripes[NUM_LOCK_STRIPES];
	bytes_vec data_buffer;

	void *base() const noexcept { return const_cast<uint8_t *>(data_buffer.data()); }

    public:
	basic_hash_table(boost::interprocess::managed_shared_memory &memory,
			       size_t num_buckets, size_t key_size,
			       size_t value_size)
		: _key_size(key_size), _value_size(value_size),
		  _num_buckets(bpftime_hasher::next_pow2(num_buckets)),
		  data_buffer(memory.get_segment_manager())
	{
		const size_t need = bpftime_rs_hash_required_size(
			num_buckets, key_size, value_size, Lru ? 1u : 0u);
		data_buffer.resize(need, 0);
		bpftime_rs_hash_init(data_buffer.data(), need, num_buckets,
				     key_size, value_size, Lru ? 1u : 0u);
	}

	void *elem_lookup(const void *key, bool mark_used = false) const noexcept
	{
		return bpftime_rs_hash_lookup_ptr(base(), key, nullptr,
						  mark_used ? 1u : 0u);
	}
	bool elem_lookup_copy(const void *key, void *value_out) const noexcept { return bpftime_rs_hash_lookup_ptr(base(), key, value_out, 0) != nullptr; }

    private:
	long locked_upsert(const void *key, const void *value, uint64_t flags,
			   bool blocking, size_t slice_offset,
			   size_t slice_size)
	{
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
			uint32_t victim[4]{};
			long evict_rc = bpftime_rs_hash_evict_prepare(
				base(), victim);
			if (evict_rc < 0 && evict_rc != -EAGAIN)
				return evict_rc;
			if (evict_rc == 0) {
				with_robust_shm_lock(
					true, blocking,
					_stripes[victim[0]], [&]() -> long {
						return bpftime_rs_hash_evict_commit(
							base(), victim[1],
							victim[2],
							victim[3]);
					},
					"bpftime_hash_map_lru");
			}
		}
	}

	long erase(const void *key, void *value_out, bool blocking,
			  size_t copy_bytes = 0)
	{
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

	int map_get_next_key(const void *key, void *next_key) const noexcept
	{
		uint8_t buf[256];
		return bpftime_rs_hash_get_next_key(base(), key, next_key,
						    buf, sizeof(buf));
	}

	bool elem_update(const void *k, const void *v) { return upsert(k, v, BPF_ANY, true, 0, _value_size) == 0; }
	bool elem_delete(const void *k) { return erase(k, nullptr, true) == 0; }
	size_t get_elem_count() const noexcept { return static_cast<size_t>(bpftime_rs_hash_count(base())); }
};

using hash_table = basic_hash_table<false>;

}
