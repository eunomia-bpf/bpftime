/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 *
 * C ABI of the panic-free no_std Rust runtime crate
 * (libbpftime_runtime_rs.a). Every function is bounds-checked on the Rust
 * side: a bad pointer or malformed input becomes a negative errno, never
 * undefined behavior.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- shared-memory raw-pointer atomics (src/shm_atomic.rs) ------------- */
void bpftime_rs_atomic_load_bytes(const uint8_t *src, uint8_t *dst,
				  size_t len);
void bpftime_rs_atomic_store_bytes(uint8_t *dst, const uint8_t *src,
				   size_t len);
void bpftime_rs_atomic_zero_bytes(uint8_t *dst, size_t len);
bool bpftime_rs_atomic_cmp_bytes(const uint8_t *a, const uint8_t *b,
				 size_t len);
bool bpftime_rs_align_up(size_t n, size_t align, size_t *out);
bool bpftime_rs_checked_mul_add(size_t base, size_t count, size_t elem_size,
				size_t *out);

/* ---- PRNG math (src/helpers.rs) ---------------------------------------- */
uint64_t bpftime_rs_splitmix64(uint64_t z);

struct bpftime_rs_prandom_step {
	uint64_t next_state;
	uint32_t value;
};
struct bpftime_rs_prandom_step bpftime_rs_prandom_u32(uint64_t state);

/* ---- bpf_csum_diff (helper 28) ----------------------------------------- */
int32_t bpftime_rs_csum_diff(const uint8_t *from, int32_t from_size,
			     const uint8_t *to, int32_t to_size, int32_t seed);

/* ---- bpf_strncmp (helper 153) ------------------------------------------ */
int32_t bpftime_rs_strncmp(const uint8_t *s1, size_t s1_sz,
			   const uint8_t *s2);

/* ---- bpf_probe_read_str plain bounded copy (helpers 41/43/45) ---------- */
int64_t bpftime_rs_probe_read_str(uint8_t *dst, size_t dstsz,
				  const uint8_t *src);

/* ---- bpf_trace_vprintk (177) / bpf_snprintf (165) ---------------------- */
int64_t bpftime_rs_vprintk_format(uint8_t *out, size_t out_cap,
				  const uint8_t *fmt, size_t fmt_size,
				  const uint64_t *args, size_t data_len);

typedef int64_t (*bpftime_rs_str_reader)(uint8_t *dst, size_t dst_size,
					 uint64_t src);
int64_t bpftime_rs_snprintf(uint8_t *out, size_t out_size, const uint8_t *fmt,
			    size_t fmt_size, const uint64_t *args,
			    size_t data_len, bpftime_rs_str_reader reader);

/* ---- bpf_strtol (105) / bpf_strtoul (106) ------------------------------ */
int32_t bpftime_rs_strtol(const uint8_t *buf, size_t size, uint64_t flags,
			  int64_t *out);
int32_t bpftime_rs_strtoul(const uint8_t *buf, size_t size, uint64_t flags,
			   uint64_t *out);

/* ---- ring-buffer dispatch (helpers 130-133) ---------------------------- */
bool bpftime_rs_ringbuf_output_flags_ok(uint64_t flags);
int64_t bpftime_rs_ringbuf_record_fd(const uint8_t *data);

/* ---- CO-RE dead-branch poison neutralization --------------------------- */
struct bpftime_rs_ebpf_inst {
	uint8_t code;
	uint8_t regs; /* low nibble: dst_reg, high nibble: src_reg */
	int16_t off;
	int32_t imm;
};
typedef void (*bpftime_rs_poison_notify)(size_t pc);
size_t bpftime_rs_neutralize_core_poison(struct bpftime_rs_ebpf_inst *insns,
					 size_t cnt,
					 bpftime_rs_poison_notify on_rewrite);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
