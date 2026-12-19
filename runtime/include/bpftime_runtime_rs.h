/* SPDX-License-Identifier: MIT */
/*
 * C ABI of the no_std bpftime runtime. The Rust side never allocates,
 * never panics (any reachable panic fails the link), and operates only on
 * caller-provided flat shared-memory buffers. The header structs are transient
 * call descriptors built per call from SHM-safe C++ members: they must not be
 * stored in shared memory because raw pointers are process-local.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* BPF_MAP_TYPE_QUEUE (is_stack=0) and BPF_MAP_TYPE_STACK (is_stack=1) */
typedef struct bpftime_rs_queue_stack_map {
	uint8_t is_stack;
	uint32_t value_size;
	uint32_t max_entries;
	uint8_t *data;
	uint64_t *state;
} bpftime_rs_queue_stack_map;

void bpftime_rs_queue_stack_init(bpftime_rs_queue_stack_map *h,
				 uint8_t is_stack, uint32_t value_size,
				 uint32_t max_entries, uint8_t *data,
				 uint64_t *state);
int64_t bpftime_rs_queue_stack_push(bpftime_rs_queue_stack_map *h,
				    const uint8_t *value, uint64_t flags);
int64_t bpftime_rs_queue_stack_read(bpftime_rs_queue_stack_map *h,
				    uint8_t *value, uint8_t pop);
uint8_t *bpftime_rs_queue_stack_lookup(bpftime_rs_queue_stack_map *h);
uint64_t bpftime_rs_queue_stack_current_size(bpftime_rs_queue_stack_map *h);

/* BPF_MAP_TYPE_BLOOM_FILTER: algo 0 = DJB2, 1 = JHASH */
typedef struct bpftime_rs_bloom_filter {
	uint32_t value_size;
	uint32_t nr_hashes;
	uint32_t seed;
	uint32_t bit_mask;
	uint8_t algo;
	uint8_t *bits;
} bpftime_rs_bloom_filter;

uint64_t bpftime_rs_bloom_bits_needed(uint32_t max_entries,
				      uint32_t nr_hashes);
void bpftime_rs_bloom_init(bpftime_rs_bloom_filter *h, uint32_t value_size,
			   uint32_t nr_hashes, uint32_t seed,
			   uint32_t bit_mask, uint8_t algo, uint8_t *bits);
int64_t bpftime_rs_bloom_push(bpftime_rs_bloom_filter *h, const uint8_t *value,
			      uint64_t flags);
int64_t bpftime_rs_bloom_peek(bpftime_rs_bloom_filter *h,
			      const uint8_t *value);

/* BPF_MAP_TYPE_STACK_TRACE */
typedef struct bpftime_rs_stack_trace_map {
	uint32_t max_entries;
	uint32_t max_stack_entries;
	uint32_t pool_size;
	uint32_t stride;
	uint32_t *buckets;
	uint64_t *slots;
	uint64_t *free_head;
} bpftime_rs_stack_trace_map;

uint8_t bpftime_rs_stacktrace_layout(uint32_t max_entries,
				     uint32_t max_stack_entries,
				     uint32_t *out_pool_size,
				     uint32_t *out_stride,
				     uint64_t *out_slots_bytes);
void bpftime_rs_stacktrace_init(bpftime_rs_stack_trace_map *h,
				uint32_t max_entries,
				uint32_t max_stack_entries,
				uint32_t pool_size, uint32_t stride,
				uint32_t *buckets, uint64_t *slots,
				uint64_t *free_head);
uint64_t bpftime_rs_hash_stack_frames(const uint64_t *frames, size_t count);
int64_t bpftime_rs_stacktrace_fill(bpftime_rs_stack_trace_map *h,
				   const uint64_t *frames, size_t count,
				   uint8_t discard_old_one,
				   uint8_t compare_only_by_hash);
uint64_t *bpftime_rs_stacktrace_lookup(bpftime_rs_stack_trace_map *h,
				       uint32_t key);
int64_t bpftime_rs_stacktrace_remove(bpftime_rs_stack_trace_map *h,
				     uint32_t key, uint64_t *value_out);
int64_t bpftime_rs_stacktrace_next_key(bpftime_rs_stack_trace_map *h,
				       const uint32_t *key,
				       uint32_t *next_key);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
