/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

/*
 * C ABI of the no_std Rust flat shared-memory core. Every routine is
 * panic-free, heap-free and exception-free; failures are reported as
 * negative errno-style codes.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed on-the-wire constants; keep in sync with ctrl_state.rs. */
#define BPFTIME_RS_CTRL_NAME_LEN 64
#define BPFTIME_RS_MAX_HANDLER_SLOTS 6144u
#define BPFTIME_RS_AGENT_PID_CAP 4096u
#define BPFTIME_RS_SERVER_PID_CAP 64u
#define BPFTIME_RS_SHM_NAME_CAP 96u
#define BPFTIME_RS_REGION_TABLE_SLOTS 6144u
#define BPFTIME_RS_VCPU_LOCKS_RESERVED 131072u

#define BPFTIME_RS_KIND_UNUSED 0u
#define BPFTIME_RS_KIND_MAP 1u
#define BPFTIME_RS_KIND_PROG 2u
#define BPFTIME_RS_KIND_LINK 3u
#define BPFTIME_RS_KIND_PERF 4u

/* Opaque flat layouts. Sizes are exposed through the *_size entry points. */
struct bpftime_rs_ctrl_segment;
struct bpftime_rs_state_segment;

/* Process-local pre-map table: fixed direct-index slots, zero heap. The
 * layout is mirrored verbatim by RegionTable/RegionSlot in Rust. */
struct bpftime_rs_region_slot {
	uint64_t gen;
	uint8_t *ptr;
	size_t len;
};
struct bpftime_rs_region_table {
	struct bpftime_rs_region_slot slots[BPFTIME_RS_REGION_TABLE_SLOTS];
};

struct bpftime_rs_ctrl_slot_view {
	uint32_t kind;
	int32_t type_id;
	uint32_t flags;
	uint32_t key_size;
	uint32_t value_size;
	uint64_t max_entries;
	uint64_t object_gen;
	uint64_t object_bytes;
	uint8_t name[BPFTIME_RS_CTRL_NAME_LEN];
};

/* Segment sizes and lifecycle. */
size_t bpftime_rs_ctrl_size(void);
size_t bpftime_rs_state_size(void);
size_t bpftime_rs_vcpu_locks_reserved(void);
int bpftime_rs_ctrl_init(struct bpftime_rs_ctrl_segment *base,
			 uint64_t created_gen);
int bpftime_rs_ctrl_check(const struct bpftime_rs_ctrl_segment *base);
int bpftime_rs_state_init(struct bpftime_rs_state_segment *base);
int bpftime_rs_state_check(const struct bpftime_rs_state_segment *base);
uint8_t *bpftime_rs_state_vcpu_ptr(struct bpftime_rs_state_segment *state);
int bpftime_rs_state_mark_vcpu_ready(struct bpftime_rs_state_segment *state);
int bpftime_rs_state_vcpu_ready(const struct bpftime_rs_state_segment *state);

/* Monotonic generation / epoch sequence. */
uint64_t bpftime_rs_state_bump_gen(struct bpftime_rs_state_segment *state);
uint64_t
bpftime_rs_state_read_gen(const struct bpftime_rs_state_segment *state);
uint64_t bpftime_rs_state_bump_epoch(struct bpftime_rs_state_segment *state);
uint64_t
bpftime_rs_state_read_epoch(const struct bpftime_rs_state_segment *state);

/* Flat handler-metadata slots. */
int bpftime_rs_ctrl_slot_set(struct bpftime_rs_ctrl_segment *ctrl, uint32_t idx,
			     uint32_t kind, int32_t type_id, uint32_t flags,
			     uint32_t key_size, uint32_t value_size,
			     uint64_t max_entries, uint64_t object_gen,
			     uint64_t object_bytes, const char *name);
int bpftime_rs_ctrl_slot_clear(struct bpftime_rs_ctrl_segment *ctrl,
			       uint32_t idx);
uint32_t bpftime_rs_ctrl_slot_get(const struct bpftime_rs_ctrl_segment *ctrl,
				  uint32_t idx,
				  struct bpftime_rs_ctrl_slot_view *out);
int bpftime_rs_ctrl_find_empty(const struct bpftime_rs_ctrl_segment *ctrl);
int bpftime_rs_ctrl_is_allocated(const struct bpftime_rs_ctrl_segment *ctrl,
				 uint32_t idx);
int bpftime_rs_ctrl_name_eq(const struct bpftime_rs_ctrl_segment *ctrl,
			    uint32_t idx, const char *name);

/* Lock-free PID tables (AtomicI32 slots, 0 = empty). */
int bpftime_rs_pid_insert(int32_t *base, size_t cap, int pid);
int bpftime_rs_pid_remove(int32_t *base, size_t cap, int pid);
int bpftime_rs_pid_reclaim(int32_t *base, size_t cap);
typedef void (*bpftime_rs_pid_callback)(int pid, void *ctx);
int bpftime_rs_pid_iterate(const int32_t *base, size_t cap,
			   bpftime_rs_pid_callback cb, void *ctx);
int32_t *
bpftime_rs_state_agent_pid_ptr(struct bpftime_rs_state_segment *state);
int32_t *
bpftime_rs_state_server_pid_ptr(struct bpftime_rs_state_segment *state);

/* Process-local pre-map table (zero heap, direct indexed access). */
size_t bpftime_rs_region_table_size(void);
int bpftime_rs_region_table_reset(struct bpftime_rs_region_table *table);
int bpftime_rs_region_table_insert(struct bpftime_rs_region_table *table,
				   size_t idx, uint64_t gen, uint8_t *map_ptr,
				   size_t len);
uint8_t *
bpftime_rs_region_table_get(const struct bpftime_rs_region_table *table,
			    size_t idx, uint64_t gen);
size_t bpftime_rs_region_table_erase(struct bpftime_rs_region_table *table,
				     size_t idx);

/* Deterministic segment names. */
int bpftime_rs_build_segment_name(uint8_t *out, const char *prefix,
				  const char *suffix);
int bpftime_rs_build_object_name(uint8_t *out, const char *prefix,
				 uint64_t gen);

/* Pure POSIX flat regions (shm_open 0600|O_CLOEXEC, ftruncate, mmap). */
int bpftime_rs_region_create(const char *name, size_t size, uint8_t **out_ptr);
int bpftime_rs_region_map(const char *name, size_t size, int writable,
			  uint8_t **out_ptr);
int bpftime_rs_region_unmap(uint8_t *map_ptr, size_t len);
int bpftime_rs_region_unlink(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* BPFTIME_RUNTIME_RS_H */
