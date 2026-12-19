/* SPDX-License-Identifier: MIT
 *
 * C ABI of the no_std bpftime runtime ring-buffer primitives. The Rust crate
 * allocates nothing and holds no state of its own: every function operates
 * on caller-owned shared-memory pointers and returns negative errno codes
 * instead of throwing or aborting.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* BPF ring buffer (BPF_MAP_TYPE_RINGBUF) */

uint64_t bpftime_rs_ringbuf_query(const uint64_t *consumer_pos,
				  const uint64_t *producer_pos,
				  uint32_t max_ent, uint64_t flags);

bool bpftime_rs_ringbuf_has_data(const uint8_t *data,
				 const uint64_t *consumer_pos,
				 const uint64_t *producer_pos,
				 uint32_t max_ent);

void *bpftime_rs_ringbuf_reserve(uint8_t *data, const uint64_t *consumer_pos,
				 uint64_t *producer_pos, uint32_t max_ent,
				 size_t size, int32_t fd, int32_t *err_out);

int32_t bpftime_rs_ringbuf_submit(uint8_t *data, uint32_t max_ent,
				  const void *sample, bool discard);

typedef int32_t (*bpftime_rs_ringbuf_fetch_cb)(void *ctx, void *data,
					       size_t len);

int32_t
bpftime_rs_ringbuf_fetch(const uint8_t *data, const uint64_t *producer_pos,
			 uint64_t *consumer_pos, uint32_t max_ent,
			 bpftime_rs_ringbuf_fetch_cb cb, void *ctx);

/* Software perf event ring */

int32_t bpftime_rs_perf_ring_init(uint64_t *data_offset, uint64_t *data_size,
				  uint64_t page_size, uint64_t ring_size);

bool bpftime_rs_perf_ring_has_data(const uint64_t *data_head,
				   const uint64_t *data_tail);

int32_t bpftime_rs_perf_ring_append(uint64_t *data_head,
				    const uint64_t *data_tail, uint8_t *base,
				    size_t ring_size, const void *buf,
				    size_t size);

int32_t bpftime_rs_perf_ring_append_lost(uint64_t *data_head,
					 const uint64_t *data_tail,
					 uint8_t *base, size_t ring_size,
					 uint64_t lost);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
