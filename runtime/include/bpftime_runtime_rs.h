/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 *
 * C ABI of the no_std Rust runtime crate. Every function operates on raw
 * shared-memory bytes owned by the caller; cross-process write stripes stay
 * on the C++ side (robust_shm_recovering_mutex).
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bpftime_rs_evict_victim {
	uint32_t stripe;
	uint32_t victim;
	uint32_t generation;
	uint32_t bucket;
};

/* Flat preallocated hash map (HASH / LRU_HASH / per-CPU variants). */
size_t bpftime_rs_hash_required_size(size_t num_buckets, size_t key_size,
				     size_t value_size, uint32_t lru);
int bpftime_rs_hash_init(void *base, size_t size, size_t num_buckets,
			 size_t key_size, size_t value_size, uint32_t lru);
uint64_t bpftime_rs_hash_count(void *base);
void *bpftime_rs_hash_lookup_ptr(void *base, const void *key,
				 uint32_t mark_used);
int bpftime_rs_hash_lookup_copy(void *base, const void *key, void *value_out);
long bpftime_rs_hash_upsert(void *base, const void *key, const void *value,
			    uint64_t flags, size_t slice_offset,
			    size_t slice_size);
long bpftime_rs_hash_erase(void *base, const void *key, void *value_out,
			   size_t copy_bytes);
long bpftime_rs_hash_evict_prepare(void *base,
				   struct bpftime_rs_evict_victim *out);
long bpftime_rs_hash_evict_commit(void *base, uint32_t victim,
				  uint32_t generation, uint32_t bucket);
int bpftime_rs_hash_get_next_key(void *base, const void *key, void *next_key,
				 void *tmp, size_t tmp_cap);
void *bpftime_rs_hash_slot_key(void *base, uint32_t idx);
void *bpftime_rs_hash_slot_value(void *base, uint32_t idx);

/* Hashing helpers shared with legacy callers (GPU map, size accounting). */
size_t bpftime_rs_hash_next_pow2(size_t n);
size_t bpftime_rs_hash_next_prime(size_t n);
uint64_t bpftime_rs_hash_hash(const void *key, size_t key_size);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
