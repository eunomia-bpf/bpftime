/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 *
 * C ABI of the no_std Rust runtime crate (libbpftime_runtime_rs.a).
 *
 * Every operation works on a caller-owned flat byte buffer: the C++ runtime
 * keeps the buffer inside its existing shared-memory allocator, so no heap
 * allocation, lock primitive, or global state lives inside the Rust crate.
 * Negative return values are negated Linux errno values.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Buffer size in bytes required for the given map geometry, 0 if invalid. */
size_t bpftime_lpm_trie_required_bytes(uint32_t key_size,
				       uint32_t value_size,
				       uint32_t max_entries);

/* Initialize an empty LPM trie inside base[0..buffer_len). Returns 0 or
 * -EINVAL. The buffer content is overwritten; it must live in shared memory
 * when multiple processes use the map. */
int64_t bpftime_lpm_trie_init(void *base, size_t buffer_len,
			      uint32_t key_size, uint32_t value_size,
			      uint32_t max_entries);

/* Return a pointer to the inline value for key, or NULL with *err_out set to
 * -ENOENT/-EINVAL/-EBUSY (err_out may be NULL). Lock-free; never allocates. */
void *bpftime_lpm_trie_lookup(void *base, const void *key, int *err_out);

/* flags: 0 = BPF_ANY, 1 = BPF_NOEXIST, 2 = BPF_EXIST. Writes must be
 * serialized by the caller's robust shared-memory mutex. */
int64_t bpftime_lpm_trie_update(void *base, const void *key,
				const void *value, uint64_t flags);

/* Delete key; returns 0 or a negative errno (-ENOENT/-EINVAL). */
int64_t bpftime_lpm_trie_delete(void *base, const void *key);

/* First-key-only iteration: key must be NULL and the trie non-empty; writes
 * prefixlen + key data into next_key. Returns 0, -ENOENT, -EBUSY, -EINVAL. */
int32_t bpftime_lpm_trie_get_next_key(void *base, const void *key,
				      void *next_key);

/* Number of values currently stored. */
uint64_t bpftime_lpm_trie_entry_count(const void *base);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
