/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime contributors
 * All rights reserved.
 */
#ifndef _LPM_TRIE_MAP_HPP
#define _LPM_TRIE_MAP_HPP

#include "bpftime_shm_safe.hpp"
#include "bpf_map/map_common_def.hpp"
#include "bpftime_runtime_rs.h"
#include "robust_shm_mutex.hpp"
#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace bpftime
{

// LPM Trie key structure (matches kernel's bpf_lpm_trie_key)
struct bpf_lpm_trie_key {
	uint32_t prefixlen; // Prefix length in bits
	uint8_t data[]; // Data in network byte order (big endian)
};

// Kernel-style LPM trie (kernel/bpf/lpm_trie.c). All trie logic lives in the
// no_std Rust staticlib (the runtime Rust crate): this facade only owns the flat
// node pool inside shared memory, serializes writers with the robust
// recovering mutex, and forwards flat byte-slice operations over the C ABI.
// Lookups stay lock-free; a Rust-side -EBUSY retry exhaustion is accounted as
// a trylock skip, exactly like the previous in-process implementation.
class lpm_trie_map_impl {
    private:
	static constexpr uint64_t BPF_NOEXIST_FLAG = 1, BPF_EXIST_FLAG = 2;

	uint32_t _key_size = 0;
	uint32_t _value_size = 0;
	uint32_t _max_entries = 0;
	mutable robust_shm_recovering_mutex _write_lock;
	bytes_vec _pool;

    public:
	// Writes take _write_lock themselves; lookups take none.
	static constexpr bool should_lock = false;
	// Creation bounds enforced by bpf_map_handler::map_init (-EINVAL).
	static constexpr uint32_t LPM_KEY_SIZE_MIN = sizeof(uint32_t) + 1;
	static constexpr uint32_t LPM_KEY_SIZE_MAX = sizeof(uint32_t) + 256;
	static constexpr uint32_t MAX_ENTRIES_LIMIT = (UINT32_MAX - 1) / 2;

	lpm_trie_map_impl(const shm_init_ctx &ctx, unsigned int key_size,
			  unsigned int value_size, unsigned int max_entries)
		: _key_size(key_size), _value_size(value_size),
		  _max_entries(max_entries),
		  _pool(bytes_vec_allocator(ctx.segment_manager()))
	{
		const size_t need = bpftime_lpm_trie_required_bytes(
			_key_size, _value_size, _max_entries);
		_pool.resize(need);
		bpftime_lpm_trie_init(_pool.data(), need, _key_size,
				      _value_size, _max_entries);
	}
	~lpm_trie_map_impl() = default;

	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		int err = 0;
		void *value = bpftime_lpm_trie_lookup(_pool.data(), key, &err);
		if (value == nullptr && err == -EBUSY)
			shm_trylock_skips.fetch_add(1,
						    std::memory_order_relaxed);
		if (err_out)
			*err_out = err;
		return value;
	}

	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true)
	{
		if (key == nullptr || value == nullptr ||
		    flags > BPF_EXIST_FLAG)
			return -EINVAL;
		return with_robust_shm_lock(
			true, from_syscall, _write_lock,
			[&]() -> long {
				return bpftime_lpm_trie_update(
					_pool.data(), key, value, flags);
			},
			"lpm_trie");
	}

	long elem_delete(const void *key, bool from_syscall = true)
	{
		if (key == nullptr)
			return -EINVAL;
		return with_robust_shm_lock(
			true, from_syscall, _write_lock,
			[&]() -> long {
				return bpftime_lpm_trie_delete(_pool.data(),
							       key);
			},
			"lpm_trie");
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		if (next_key == nullptr)
			return -EINVAL;
		return bpftime_lpm_trie_get_next_key(_pool.data(), key,
						     next_key);
	}

	// These operations are not applicable to LPM Trie
	long map_push_elem(const void *value, uint64_t flags)
	{
		(void)value;
		(void)flags;
		return -ENOTSUP;
	}
	long map_pop_elem(void *value)
	{
		(void)value;
		return -ENOTSUP;
	}
	long map_peek_elem(void *value)
	{
		(void)value;
		return -ENOTSUP;
	}

	unsigned int get_key_size() const
	{
		return _key_size;
	}
	unsigned int get_value_size() const
	{
		return _value_size;
	}
	unsigned int get_max_entries() const
	{
		return _max_entries;
	}
	size_t get_current_entries() const
	{
		return bpftime_lpm_trie_entry_count(_pool.data());
	}
};

} // namespace bpftime

#endif // _LPM_TRIE_MAP_HPP
