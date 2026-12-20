// SPDX-License-Identifier: MIT
//! C ABI boundary; map shims remain until Rust owns control state and dispatch.
//! The one-line-per-symbol table keeps the complete ABI easy to compare.
use crate::map::array::{BpfSyscall, ProgArrayNotify, ProgFdValidate};
use crate::{
    map::{
        array, bloom_filter, hash, lpm_trie, perf, queue,
        ringbuf::{self, RingbufFetchCb},
        stack_trace,
    },
    prog::helpers::{self, PoisonNotify, ProbeRead},
};
use core::ffi::c_void;

#[repr(C)]
pub struct QueueStackMap {
    pub(crate) is_stack: u8,
    pub(crate) value_size: u32,
    pub(crate) max_entries: u32,
    pub(crate) data: *mut u8,
    pub(crate) state: *mut u64,
}
#[repr(C)]
pub struct BloomFilter {
    pub(crate) value_size: u32,
    pub(crate) nr_hashes: u32,
    pub(crate) seed: u32,
    pub(crate) bit_mask: u32,
    pub(crate) algo: u8,
    pub(crate) bits: *mut u8,
}
#[repr(C)]
pub struct StackTraceMap {
    pub(crate) max_entries: u32,
    pub(crate) max_stack_entries: u32,
    pub(crate) pool_size: u32,
    pub(crate) stride: u32,
    pub(crate) buckets: *mut u64,
    pub(crate) slots: *mut u64,
    pub(crate) free_head: *mut u64,
}

// compiler_builtins in the staticlib keeps a weak DW.ref to the EH
// personality routine. The crate is built with panic = "abort", so unwinding
// never runs; define the symbol locally to keep the C++ link self-contained
// (no libstd/libunwind dependency on the runtime link line).
#[cfg(not(test))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

// Transitional array ABI kept for existing C consumers.
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_lookup(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
) -> *mut u8 {
    array::bpftime_runtime_rs_array_lookup(data, value_size, max_entries, key)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_update(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    array::bpftime_runtime_rs_array_update(data, value_size, max_entries, key, value, flags)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    err_out: *mut i32,
) -> *mut u8 {
    array::bpftime_runtime_rs_percpu_lookup(
        data,
        stride,
        max_entries,
        slot_count,
        key,
        cpu,
        err_out,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup_bounded(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    cpu_limit: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    array::bpftime_runtime_rs_percpu_lookup_bounded(
        data,
        stride,
        max_entries,
        slot_count,
        cpu_limit,
        key,
        cpu,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    value_size: usize,
    flags: u64,
    cpu: i32,
) -> i64 {
    array::bpftime_runtime_rs_percpu_update(
        data,
        stride,
        max_entries,
        slot_count,
        key,
        value,
        value_size,
        flags,
        cpu,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update_userspace(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    ncpu: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    array::bpftime_runtime_rs_percpu_update_userspace(
        data,
        stride,
        max_entries,
        slot_count,
        ncpu,
        key,
        value,
        flags,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_slot(
    data: *mut u8,
    max_entries: u32,
    index: i64,
) -> *mut i32 {
    array::bpftime_runtime_rs_i32_slot(data, max_entries, index)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    array::bpftime_runtime_rs_i32_store_release(slot, value)
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_next_key(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    next_key: *mut u8,
) -> i64 {
    array::bpftime_runtime_rs_array_next_key(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        next_key,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_lookup(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    fd_scratch: *mut i32,
    err_out: *mut i32,
    is_prog_fd: ProgFdValidate,
    syscall: Option<BpfSyscall>,
) -> *mut u8 {
    array::bpftime_runtime_rs_array_elem_lookup(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        cpu,
        fd_scratch,
        err_out,
        is_prog_fd,
        syscall,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_lookup_on_cpu(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    array::bpftime_runtime_rs_array_elem_lookup_on_cpu(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        cpu,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_lookup_userspace(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
) -> *mut u8 {
    array::bpftime_runtime_rs_array_elem_lookup_userspace(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_update(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
    cpu: i32,
    is_prog_fd: ProgFdValidate,
    notify: ProgArrayNotify,
    syscall: Option<BpfSyscall>,
) -> i64 {
    array::bpftime_runtime_rs_array_elem_update(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        value,
        flags,
        cpu,
        is_prog_fd,
        notify,
        syscall,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_update_userspace(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    array::bpftime_runtime_rs_array_elem_update_userspace(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        value,
        flags,
    )
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_elem_delete(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    notify: ProgArrayNotify,
) -> i64 {
    array::bpftime_runtime_rs_array_elem_delete(
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
        key,
        notify,
    )
}

#[no_mangle]
pub extern "C" fn bpftime_rs_hash_required_size(n: usize, k: usize, v: usize, lru: u32) -> usize {
    hash::bpftime_rs_hash_required_size(n, k, v, lru)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_init(
    base: *mut u8,
    size: usize,
    n: usize,
    k: usize,
    v: usize,
    lru: u32,
) -> i32 {
    hash::bpftime_rs_hash_init(base, size, n, k, v, lru)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_count(base: *mut u8) -> u64 {
    hash::bpftime_rs_hash_count(base)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_lookup_ptr(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    mark_used: u32,
) -> *mut u8 {
    hash::bpftime_rs_hash_lookup_ptr(base, key, value_out, mark_used)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_pow2(n: usize) -> usize {
    hash::bpftime_rs_hash_next_pow2(n)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_hash(key: *const u8, key_size: usize) -> u64 {
    hash::bpftime_rs_hash_hash(key, key_size)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_upsert(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
    slice_offset: usize,
    slice_size: usize,
) -> i64 {
    hash::bpftime_rs_hash_upsert(base, key, value, flags, slice_offset, slice_size)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_erase(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    copy_bytes: usize,
) -> i64 {
    hash::bpftime_rs_hash_erase(base, key, value_out, copy_bytes)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_prepare(base: *mut u8, out: *mut u32) -> i64 {
    hash::bpftime_rs_hash_evict_prepare(base, out)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_commit(
    base: *mut u8,
    victim: u32,
    generation: u32,
    bucket: u32,
) -> i64 {
    hash::bpftime_rs_hash_evict_commit(base, victim, generation, bucket)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_get_next_key(
    base: *mut u8,
    key: *const u8,
    next_key: *mut u8,
    tmp: *mut u8,
    tmp_cap: usize,
) -> i32 {
    hash::bpftime_rs_hash_get_next_key(base, key, next_key, tmp, tmp_cap)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_prime(n: usize) -> usize {
    hash::bpftime_rs_hash_next_prime(n)
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_lpm_required_bytes(
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> usize {
    lpm_trie::bpftime_runtime_rs_lpm_required_bytes(key_size, value_size, max_entries)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_init(
    base: *mut u8,
    buffer_len: usize,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> i64 {
    lpm_trie::bpftime_runtime_rs_lpm_init(base, buffer_len, key_size, value_size, max_entries)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_lookup(
    base: *mut u8,
    key: *const u8,
    err_out: *mut i32,
) -> *mut u8 {
    lpm_trie::bpftime_runtime_rs_lpm_lookup(base, key, err_out)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_update(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    lpm_trie::bpftime_runtime_rs_lpm_update(base, key, value, flags)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_delete(base: *mut u8, key: *const u8) -> i64 {
    lpm_trie::bpftime_runtime_rs_lpm_delete(base, key)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_next_key(
    base: *mut u8,
    key: *const u8,
    out_key: *mut u8,
) -> i32 {
    lpm_trie::bpftime_runtime_rs_lpm_next_key(base, key, out_key)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 {
    lpm_trie::bpftime_runtime_rs_lpm_entry_count(base)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_splitmix64(z: u64) -> u64 {
    helpers::bpftime_rs_splitmix64(z)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prandom_u32(state: *mut u64) -> u32 {
    helpers::bpftime_rs_prandom_u32(state)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_csum_diff(
    from: *const u8,
    from_size: i32,
    to: *const u8,
    to_size: i32,
    seed: i32,
) -> i64 {
    helpers::bpftime_csum_diff(from, from_size, to, to_size, seed)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    helpers::bpftime_strncmp(a, size, b)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    helpers::bpftime_rs_probe_read_str(dst, size, src)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_trace_printk(fmt: u64, _size: u64, a: u64, b: u64, c: u64) -> u64 {
    helpers::bpftime_trace_printk(fmt, _size, a, b, c)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    helpers::bpftime_trace_vprintk(fmt, size, data, len)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_snprintf(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
    read: ProbeRead,
) -> u64 {
    helpers::bpftime_rs_snprintf(dst, size, fmt, data, len, read)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_neutralize_core_poison(
    insns: *mut u8,
    count: usize,
    context: *const u8,
    notify: PoisonNotify,
) {
    helpers::bpftime_rs_neutralize_core_poison(insns, count, context, notify)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_push(
    h: *mut QueueStackMap,
    value: *const u8,
    flags: u64,
) -> i64 {
    queue::bpftime_rs_queue_stack_push(h, value, flags)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_read(
    h: *mut QueueStackMap,
    value: *mut u8,
    pop: u8,
) -> i64 {
    queue::bpftime_rs_queue_stack_read(h, value, pop)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    queue::bpftime_rs_queue_stack_lookup(h)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_current_size(h: *mut QueueStackMap) -> u64 {
    queue::bpftime_rs_queue_stack_current_size(h)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_bloom_bits_needed(entries: u32, hashes: u32) -> u64 {
    bloom_filter::bpftime_rs_bloom_bits_needed(entries, hashes)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_push(
    h: *mut BloomFilter,
    value: *const u8,
    flags: u64,
) -> i64 {
    bloom_filter::bpftime_rs_bloom_push(h, value, flags)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 {
    bloom_filter::bpftime_rs_bloom_peek(h, value)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_layout(
    entries: u32,
    depth: u32,
    pool: *mut u32,
    stride: *mut u32,
    bytes: *mut u64,
) -> u8 {
    stack_trace::bpftime_rs_stacktrace_layout(entries, depth, pool, stride, bytes)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_init(h: *mut StackTraceMap) {
    stack_trace::bpftime_rs_stacktrace_init(h)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 {
    stack_trace::bpftime_rs_hash_stack_frames(frames, count)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_fill(
    h: *mut StackTraceMap,
    frames: *const u64,
    count: usize,
    reuse: u8,
    fast: u8,
) -> i64 {
    stack_trace::bpftime_rs_stacktrace_fill(h, frames, count, reuse, fast)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 {
    stack_trace::bpftime_rs_stacktrace_lookup(h, key)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_remove(
    h: *mut StackTraceMap,
    key: u32,
    out: *mut u64,
) -> i64 {
    stack_trace::bpftime_rs_stacktrace_remove(h, key, out)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_next_key(
    h: *mut StackTraceMap,
    key: *const u32,
    next: *mut u32,
) -> i64 {
    stack_trace::bpftime_rs_stacktrace_next_key(h, key, next)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_query(
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
    flags: u64,
) -> u64 {
    ringbuf::bpftime_rs_ringbuf_query(consumer_pos, producer_pos, max_ent, flags)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_has_data(
    data: *const u8,
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
) -> u8 {
    ringbuf::bpftime_rs_ringbuf_has_data(data, consumer_pos, producer_pos, max_ent)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_reserve(
    data: *mut u8,
    consumer_pos: *const u64,
    producer_pos: *mut u64,
    max_ent: u32,
    size: usize,
    fd: i32,
    err_out: *mut i32,
) -> *mut u8 {
    ringbuf::bpftime_rs_ringbuf_reserve(
        data,
        consumer_pos,
        producer_pos,
        max_ent,
        size,
        fd,
        err_out,
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_submit(
    data: *mut u8,
    max_ent: u32,
    sample: *const u8,
    discard: u8,
) -> i32 {
    ringbuf::bpftime_rs_ringbuf_submit(data, max_ent, sample, discard)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_fetch(
    data: *const u8,
    producer_pos: *const u64,
    consumer_pos: *mut u64,
    max_ent: u32,
    cb: Option<RingbufFetchCb>,
    ctx: *mut c_void,
) -> i32 {
    ringbuf::bpftime_rs_ringbuf_fetch(data, producer_pos, consumer_pos, max_ent, cb, ctx)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64,
    data_size: *mut u64,
    page_size: u64,
    ring_size: u64,
) -> i32 {
    perf::bpftime_rs_perf_ring_init(data_offset, data_size, page_size, ring_size)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64,
    data_tail: *const u64,
) -> u8 {
    perf::bpftime_rs_perf_ring_has_data(data_head, data_tail)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    buf: *const u8,
    size: usize,
) -> i32 {
    perf::bpftime_rs_perf_ring_append(head, tail, base, ring_size, buf, size)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append_lost(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    lost: u64,
) -> i32 {
    perf::bpftime_rs_perf_ring_append_lost(head, tail, base, ring_size, lost)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_init(table: *mut u8, capacity: u32) {
    crate::shm::handler_manager::bpftime_rs_handler_table_init(table, capacity)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_is_allocated(
    table: *const u8,
    capacity: u32,
    fd: i32,
) -> i32 {
    crate::shm::handler_manager::bpftime_rs_handler_table_is_allocated(table, capacity, fd)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_find_free(table: *const u8, capacity: u32) -> i32 {
    crate::shm::handler_manager::bpftime_rs_handler_table_find_free(table, capacity)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_reserve(table: *mut u8, capacity: u32, fd: i32) -> i32 {
    crate::shm::handler_manager::bpftime_rs_handler_table_reserve(table, capacity, fd)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_publish(table: *mut u8, capacity: u32, fd: i32) {
    crate::shm::handler_manager::bpftime_rs_handler_table_publish(table, capacity, fd)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_clear(table: *mut u8, capacity: u32, fd: i32) {
    crate::shm::handler_manager::bpftime_rs_handler_table_clear(table, capacity, fd)
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_config_from_env(out: *mut u8, default_log_output: *const u8) {
    crate::shm::config::bpftime_runtime_rs_config_from_env(out, default_log_output)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_bootstrap_reload() {
    crate::shm::config::bpftime_runtime_rs_bootstrap_reload()
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_bootstrap_get() -> *const u8 {
    crate::shm::config::bpftime_runtime_rs_bootstrap_get()
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_probe_window_set(config: *const u8) {
    crate::shm::config::bpftime_runtime_rs_probe_window_set(config)
}

// Low 13 bits hold window size+1; C++ helpers read this through atomic_ref.
#[no_mangle]
pub static mut probe_read_window_config_snapshot: u32 = 0;

#[no_mangle]
pub extern "C" fn __ebpf_call_find_ufunc_id(func_name: *const u8) -> i64 {
    crate::prog::ufunc::__ebpf_call_find_ufunc_id(func_name)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_ufunc_register(id: u64, info: *const u8) {
    crate::prog::ufunc::bpftime_runtime_rs_ufunc_register(id, info)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_ufunc_resolve(info: *const u8, resolver: *const u8) -> i32 {
    crate::prog::ufunc::bpftime_runtime_rs_ufunc_resolve(info, resolver)
}
#[no_mangle]
pub extern "C" fn __ebpf_call_ufunc_dispatcher(id: u64, arg_list: u64) -> u64 {
    crate::prog::ufunc::__ebpf_call_ufunc_dispatcher(id, arg_list)
}
#[no_mangle]
pub extern "C" fn bpftime_possible_cpus() -> i32 {
    crate::prog::platform::bpftime_possible_cpus()
}
#[no_mangle]
pub extern "C" fn bpftime_get_current_cpu() -> i32 {
    crate::prog::platform::bpftime_get_current_cpu()
}
#[no_mangle]
pub extern "C" fn my_sched_getcpu() -> i32 {
    crate::prog::platform::my_sched_getcpu()
}
#[no_mangle]
pub extern "C" fn bpftime_get_perf_output_cpu() -> i32 {
    crate::prog::platform::bpftime_get_perf_output_cpu()
}
#[no_mangle]
pub extern "C" fn bpftime_vcpu_slot_count() -> i32 {
    crate::prog::platform::bpftime_vcpu_slot_count()
}
#[no_mangle]
pub extern "C" fn bpftime_claim_or_get_async_slot() -> i32 {
    crate::prog::platform::bpftime_claim_or_get_async_slot()
}
#[no_mangle]
pub extern "C" fn bpftime_rs_async_tail_call_hit_slot(rule_idx: u32) -> *mut u8 {
    crate::prog::platform::bpftime_rs_async_tail_call_hit_slot(rule_idx)
}
#[no_mangle]
pub extern "C" fn bpftime_enter_bpf_exec(prefer_async_slot: bool) -> bool {
    crate::prog::platform::bpftime_enter_bpf_exec(prefer_async_slot)
}
#[no_mangle]
pub extern "C" fn bpftime_leave_bpf_exec() {
    crate::prog::platform::bpftime_leave_bpf_exec()
}
#[no_mangle]
pub extern "C" fn bpftime_vcpu_override_enter(
    vcpu: i32,
    prev_cpu: *mut i32,
    prev_leased: *mut bool,
) {
    crate::prog::platform::bpftime_vcpu_override_enter(vcpu, prev_cpu, prev_leased)
}
#[no_mangle]
pub extern "C" fn bpftime_vcpu_override_leave(prev_cpu: i32, prev_leased: bool) {
    crate::prog::platform::bpftime_vcpu_override_leave(prev_cpu, prev_leased)
}
