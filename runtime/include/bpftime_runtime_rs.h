/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 *
 * Unified C ABI of the single no_std Rust runtime crate
 * (libbpftime_runtime_rs.a, built from runtime/Cargo.toml).
 *
 * Every operation works on caller-owned flat byte buffers that the C++
 * runtime keeps inside its existing shared-memory allocator: the Rust crate
 * performs no heap allocation, holds no global state, and introduces no lock
 * primitive. Negative return values are negated Linux errno values.
 *
 * This one header covers every module: LPM trie, ring buffer and software
 * perf buffers, array/per-CPU/prog-array maps, lock-free hash/LRU maps,
 * queue/stack/bloom/stack-trace maps, flat shared-memory region and control
 * state, and the pure BPF program helper core.
 */
#ifndef BPFTIME_RUNTIME_RS_H
#define BPFTIME_RUNTIME_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* ==== LPM trie maps (runtime/src/lpm_trie.rs) ==== */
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

/* ==== BPF ring buffer and software perf-event rings (runtime/src/ringbuf.rs) ==== */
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

/* ==== Array, per-CPU array and prog (i32) array maps (runtime/src/array_map.rs) ==== */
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

/* ==== Lock-free hash, LRU and per-CPU hash maps (runtime/src/hash_map.rs) ==== */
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

/* ==== Queue, stack, bloom filter and stack-trace maps (runtime/src/misc_maps.rs) ==== */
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

/* ==== Flat shared-memory regions and control state (runtime/src/shm_region.rs, ctrl_state.rs) ==== */
#endif

/* Fixed on-the-wire constants; keep in sync with ctrl_state.rs. */
#define BPFTIME_RS_CTRL_NAME_LEN 64
#define BPFTIME_RS_MAX_HANDLER_SLOTS 6144u
#define BPFTIME_RS_AGENT_PID_CAP 4096u
#define BPFTIME_RS_SERVER_PID_CAP 64u
#define BPFTIME_RS_SHM_NAME_CAP 96u
#define BPFTIME_RS_REGION_TABLE_SLOTS 6144u
#define BPFTIME_RS_VCPU_LOCKS_RESERVED 65536u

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

/* ==== Pure BPF program helper core (runtime/src/helpers.rs) ==== */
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
