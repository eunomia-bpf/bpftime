/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

/*
 * C ABI of the panic-free no_std Rust runtime core. Every function works on
 * a caller-owned flat byte slice inside preallocated shared memory; the Rust
 * side never allocates, throws, or panics. Sizes that overflow return
 * UINT64_MAX, lookups return NULL, mutations return a negative errno code.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* BPF_MAP_TYPE_ARRAY / BPF_MAP_TYPE_ARRAY_OF_MAPS flat byte array. */
uint64_t bpftime_runtime_rs_array_required_bytes(uint32_t value_size,
					      uint32_t max_entries);
void *bpftime_runtime_rs_array_lookup(void *data, size_t value_size,
				   uint32_t max_entries, const void *key);
int64_t bpftime_runtime_rs_array_update(void *data, size_t value_size,
				     uint32_t max_entries, const void *key,
				     const void *value, uint64_t flags);
int32_t bpftime_runtime_rs_array_next_key(uint32_t max_entries, const void *key,
				       void *next_key);

/* BPF_MAP_TYPE_PERCPU_ARRAY: 8-byte per-CPU stride over possible CPUs. */
size_t bpftime_runtime_rs_percpu_stride(uint32_t value_size);
uint64_t bpftime_runtime_rs_percpu_required_bytes(uint32_t max_entries,
						uint32_t slot_count,
						size_t stride);
void *bpftime_runtime_rs_percpu_lookup(void *data, size_t stride,
				    uint32_t max_entries, uint32_t slot_count,
				    const void *key, int32_t cpu,
				    int32_t *err_out);
void *bpftime_runtime_rs_percpu_lookup_on_cpu(void *data, size_t stride,
					   uint32_t max_entries, uint32_t ncpu,
					   uint32_t slot_count,
					   const void *key, uint32_t cpu);
int64_t bpftime_runtime_rs_percpu_update(void *data, size_t stride,
				      uint32_t max_entries,
				      uint32_t slot_count, const void *key,
				      const void *value, size_t value_size,
				      uint64_t flags, int32_t cpu);
void *bpftime_runtime_rs_percpu_lookup_userspace(void *data, size_t stride,
					      uint32_t max_entries,
					      uint32_t slot_count,
					      const void *key);
int64_t bpftime_runtime_rs_percpu_update_userspace(
	void *data, size_t stride, uint32_t max_entries, uint32_t slot_count,
	uint32_t ncpu, const void *key, const void *value, uint64_t flags);
int32_t bpftime_runtime_rs_percpu_next_key(uint32_t max_entries, const void *key,
					void *next_key);

/* Dense signed 32-bit slot arrays: PROG_ARRAY, PERF_EVENT_ARRAY, map fd slots. */
uint64_t bpftime_runtime_rs_i32_required_bytes(uint32_t max_entries);
void bpftime_runtime_rs_i32_fill(void *data, uint32_t max_entries,
			      int32_t pattern);
int32_t *bpftime_runtime_rs_i32_slot(void *data, uint32_t max_entries,
				  int64_t index);
int32_t bpftime_runtime_rs_i32_load_relaxed(const int32_t *slot);
void bpftime_runtime_rs_i32_store_release(int32_t *slot, int32_t value);
int32_t bpftime_runtime_rs_i32_next_key(uint32_t max_entries, const void *key,
				     void *next_key);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
