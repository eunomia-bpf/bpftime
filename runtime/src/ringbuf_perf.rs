/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Panic-free ring protocols behind a C ABI over raw pointers into
//! caller-owned preallocated shared memory: the BPF ringbuf (8-byte BUSY/
//! DISCARD headers on a power-of-two area with acquire/release positions) and
//! the software perf ring (8-byte aligned straddling records, monotonic
//! head/tail, one byte of slack). No allocation, lock or errno write; errors
//! are negative errno codes and cross-process words use atomics on raw
//! pointers, never slices. Every `# Safety` below assumes the same contract:
//! pointers reference the caller's initialised storage and sizes are valid.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const E2BIG: i32 = 7; // small errno subset, identical on Linux and Darwin
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const BUSY_BIT: u32 = 1 << 31; // BPF ringbuf header bits (linux/bpf.h)
const DISCARD_BIT: u32 = 1 << 30;
const HEADER_BITS: u32 = BUSY_BIT | DISCARD_BIT;
const HDR_SZ: usize = 8;
const PERF_RECORD_LOST: u32 = 2; // software perf records (linux/perf_event.h)
const PERF_RECORD_SAMPLE: u32 = 9;
const ALIGN: usize = 8;
const SAMPLE_RAW_SZ: usize = 12;
const SAMPLE_LOST_SZ: usize = 32;
const MAX_PAYLOAD: usize = u16::MAX as usize - SAMPLE_RAW_SZ - (ALIGN - 1);

#[repr(C)] struct RingHeader { len: u32, fd: i32 }
#[repr(C)] struct PerfHeader { typ: u32, misc: u16, size: u16 }
#[repr(C)] struct PerfSampleRaw { header: PerfHeader, payload_size: u32 }
#[repr(C)] struct PerfSampleLost { header: PerfHeader, id: u64, lost: u64, sample_id: u64 }

/// Consumer callback for [`bpftime_rs_ringbuf_fetch`]; negative stops draining.
pub type RingbufFetchCb =
    extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

// Cross-process atomic accessors over raw position/header words.
unsafe fn load64(p: *const u64) -> u64 { (*p.cast::<AtomicU64>()).load(Ordering::Acquire) }
unsafe fn store64(p: *mut u64, v: u64) { (*p.cast::<AtomicU64>()).store(v, Ordering::Release) }
unsafe fn load32(p: *const u32) -> u32 { (*p.cast::<AtomicU32>()).load(Ordering::Acquire) }
unsafe fn store32(p: *mut u32, v: u32) { (*p.cast::<AtomicU32>()).store(v, Ordering::Release) }
unsafe fn xchg32(p: *mut u32, v: u32) -> u32 { (*p.cast::<AtomicU32>()).swap(v, Ordering::AcqRel) }

/// libbpf `roundup_len()`: strip the header bits and round up to 8 bytes.
fn roundup_len(len: u32) -> Option<u64> {
    ((len & !HEADER_BITS) as u64).checked_add(HDR_SZ as u64)?
        .checked_add((ALIGN - 1) as u64).map(|v| v & !((ALIGN - 1) as u64))
}

/// Copy `n` bytes at ring `offset`, splitting once on a power-of-two wrap.
unsafe fn write_wrapped(base: *mut u8, ring_size: usize, offset: u64, src: *const u8, n: usize) {
    if n == 0 { return; }
    let start = (offset as usize) & (ring_size - 1);
    let first = ring_size - start;
    if n <= first {
        ptr::copy_nonoverlapping(src, base.add(start), n);
    } else {
        ptr::copy_nonoverlapping(src, base.add(start), first);
        ptr::copy_nonoverlapping(src.add(first), base, n - first);
    }
}

/// Append a possibly two-part perf record; the one-byte slack keeps head==tail
/// meaning "empty".
unsafe fn append_parts(head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize,
                       first: *const u8, first_size: usize, second: *const u8,
                       second_size: usize, padding: usize) -> i32 {
    let record_size = match first_size.checked_add(second_size)
        .and_then(|v| v.checked_add(padding)) { Some(v) => v, None => return -EINVAL };
    if record_size > ring_size { return -ENOSPC; }
    let (h, t) = (load64(head), load64(tail));
    if h < t { return -EINVAL; }
    let used = (h - t) as usize;
    if used >= ring_size || ring_size - used <= record_size { return -ENOSPC; }
    write_wrapped(base, ring_size, h, first, first_size);
    if second_size > 0 && !second.is_null() {
        let off = match h.checked_add(first_size as u64) { Some(v) => v, None => return -EINVAL };
        write_wrapped(base, ring_size, off, second, second_size);
    }
    let new_head = match h.checked_add(record_size as u64) { Some(v) => v, None => return -EINVAL };
    store64(head, new_head);
    0
}

// --- BPF ring buffer (BPF_MAP_TYPE_RINGBUF) -------------------------------

/// `bpf_ringbuf_query()` lock-free reads; flags: 0 avail, 1 size, 2 consumer,
/// 3 producer, unknown -> 0.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_query(
    consumer_pos: *const u64, producer_pos: *const u64, max_ent: u32, flags: u64) -> u64 {
    if consumer_pos.is_null() || producer_pos.is_null() || max_ent == 0 { return 0; }
    match flags {
        0 => load64(producer_pos).wrapping_sub(load64(consumer_pos)),
        1 => max_ent as u64,
        2 => load64(consumer_pos),
        3 => load64(producer_pos),
        _ => 0,
    }
}

/// Whether the oldest published record is ready for a consumer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_has_data(
    data: *const u8, consumer_pos: *const u64, producer_pos: *const u64, max_ent: u32) -> u8 {
    let cap = max_ent as usize;
    if data.is_null() || consumer_pos.is_null() || producer_pos.is_null()
        || cap == 0 || !cap.is_power_of_two()
        || load64(consumer_pos) >= load64(producer_pos) { return 0; }
    let off = (load64(consumer_pos) as usize) & (cap - 1);
    u8::from(load32(data.add(off) as *const u32) & BUSY_BIT == 0)
}

/// Reserve `size` payload bytes; the caller holds the cross-process reserve
/// lock. Null on failure with a negative errno in `err_out` when non-null.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_reserve(
    data: *mut u8, consumer_pos: *const u64, producer_pos: *mut u64, max_ent: u32,
    size: usize, fd: i32, err_out: *mut i32) -> *mut u8 {
    let fail = |code: i32| -> *mut u8 {
        if !err_out.is_null() { err_out.write(code); }
        ptr::null_mut()
    };
    if data.is_null() || consumer_pos.is_null() || producer_pos.is_null() { return fail(-EINVAL); }
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() || size & (HEADER_BITS as usize) != 0 { return fail(-EINVAL); }
    let total = match size.checked_add(HDR_SZ).and_then(|v| v.checked_add(ALIGN - 1))
        .map(|v| v & !(ALIGN - 1)) { Some(v) if v <= cap => v, _ => return fail(-E2BIG) };
    let (cons, prod) = (load64(consumer_pos), load64(producer_pos));
    let off = (prod as usize) & (cap - 1);
    // A record crossing the end stays contiguous: write a DISCARD padding
    // header for the tail and restart the real record on the next lap.
    let need_padding = off.checked_add(total).map_or(true, |end| end > cap);
    let record_pos = if need_padding {
        match (prod as usize).checked_sub(off).and_then(|v| v.checked_add(cap)) {
            Some(v) => v as u64, None => return fail(-ENOSPC),
        }
    } else { prod };
    if record_pos < cons || (record_pos - cons) as usize + total > cap
        || (record_pos as usize).checked_add(total).is_none() { return fail(-ENOSPC); }
    let header_off = if need_padding {
        let pad_len = match cap.checked_sub(off).and_then(|v| v.checked_sub(HDR_SZ)) {
            Some(v) => v as u32, None => return fail(-ENOSPC),
        };
        let pad = data.add(off) as *mut RingHeader;
        ptr::addr_of_mut!((*pad).fd).write(fd);
        store32(ptr::addr_of_mut!((*pad).len), pad_len | DISCARD_BIT);
        0
    } else { off };
    let header = data.add(header_off) as *mut RingHeader;
    ptr::addr_of_mut!((*header).fd).write(fd);
    let size32 = match u32::try_from(size) { Ok(v) => v, Err(_) => return fail(-E2BIG) };
    // Publish the BUSY header before advancing producer_pos, so a producer
    // killed mid-reserve leaves a recoverable ring for the next lock owner.
    store32(ptr::addr_of_mut!((*header).len), size32 | BUSY_BIT);
    store64(producer_pos, record_pos + total as u64);
    match header_off.checked_add(HDR_SZ) {
        Some(sample_off) if sample_off <= cap => data.add(sample_off),
        _ => fail(-ENOSPC),
    }
}

/// Commit or discard a reserved record by clearing its BUSY header bit.
/// # Safety: `sample` came from [`bpftime_rs_ringbuf_reserve`] of this ring.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_submit(
    data: *mut u8, max_ent: u32, sample: *const u8, discard: u8) -> i32 {
    let cap = max_ent as usize;
    if data.is_null() || sample.is_null() || cap == 0 || !cap.is_power_of_two() { return -EINVAL; }
    let diff = match (sample as usize).checked_sub(data as usize) {
        Some(d) if (HDR_SZ..=cap).contains(&d) => d, _ => return -EINVAL,
    };
    let len_ptr = ptr::addr_of_mut!(
        (*data.add((cap + diff - HDR_SZ) & (cap - 1)).cast::<RingHeader>()).len);
    let mut new_len = load32(len_ptr) & !BUSY_BIT;
    if discard != 0 { new_len |= DISCARD_BIT; }
    xchg32(len_ptr, new_len);
    0
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_fetch(
    data: *const u8, producer_pos: *const u64, consumer_pos: *mut u64, max_ent: u32,
    cb: Option<RingbufFetchCb>, ctx: *mut c_void) -> i32 {
    let cap = max_ent as usize;
    if data.is_null() || producer_pos.is_null() || consumer_pos.is_null()
        || cap == 0 || !cap.is_power_of_two() { return -EINVAL; }
    let callback = match cb { Some(f) => f, None => return -EINVAL };
    let (mask, mut cons, mut cnt) = (cap - 1, load64(consumer_pos), 0i64);
    loop {
        let mut got_new_data = false;
        let prod = load64(producer_pos);
        while cons < prod {
            let off = (cons as usize) & mask;
            let len = load32(data.add(off) as *const u32);
            if len & BUSY_BIT != 0 { return cnt as i32; }
            got_new_data = true;
            let step = match roundup_len(len) { Some(v) => v, None => return cnt as i32 };
            cons = match cons.checked_add(step) { Some(v) => v, None => return cnt as i32 };
            if len & DISCARD_BIT == 0 {
                let sample_off = match off.checked_add(HDR_SZ) {
                    Some(v) if v <= cap => v, _ => return cnt as i32,
                };
                let rc = callback(ctx, data.add(sample_off) as *mut c_void,
                                  (len & !HEADER_BITS) as usize);
                if rc < 0 { store64(consumer_pos, cons); return rc; }
                cnt = cnt.saturating_add(1);
            }
            store64(consumer_pos, cons);
        }
        if !got_new_data { break; }
    }
    cnt as i32
}

// --- software perf event ring ---------------------------------------------

/// Publish geometry into the `perf_event_mmap_page` header.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64, data_size: *mut u64, page_size: u64, ring_size: u64) -> i32 {
    if data_offset.is_null() || data_size.is_null() || ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
    store64(data_offset, page_size);
    store64(data_size, ring_size);
    0
}

/// Whether the consumer has an unread record.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64, data_tail: *const u64) -> u8 {
    if data_head.is_null() || data_tail.is_null() { return 0; }
    u8::from(load64(data_head) != load64(data_tail))
}

/// Append a `PERF_RECORD_SAMPLE` of `size` payload bytes. 0, or -E2BIG/-ENOSPC
/// /-EINVAL.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append(
    head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize,
    buf: *const u8, size: usize) -> i32 {
    if head.is_null() || tail.is_null() || base.is_null() || ring_size == 0
        || !ring_size.is_power_of_two() || (size > 0 && buf.is_null()) { return -EINVAL; }
    if size > MAX_PAYLOAD { return -E2BIG; }
    let record_size = match size.checked_add(SAMPLE_RAW_SZ)
        .and_then(|v| v.checked_add(ALIGN - 1)).map(|v| v & !(ALIGN - 1)) {
        Some(v) => v, None => return -E2BIG,
    };
    let header_size = match u16::try_from(record_size) { Ok(v) => v, Err(_) => return -E2BIG };
    // payload_size excludes the 12-byte raw sample prefix.
    let payload_size = match u32::try_from(record_size - SAMPLE_RAW_SZ) {
        Ok(v) => v, Err(_) => return -E2BIG,
    };
    let raw = PerfSampleRaw { header: PerfHeader { typ: PERF_RECORD_SAMPLE, misc: 0, size: header_size },
                              payload_size };
    append_parts(head, tail, base, ring_size, &raw as *const PerfSampleRaw as *const u8,
                 SAMPLE_RAW_SZ, buf, size, record_size - SAMPLE_RAW_SZ - size)
}

/// Append a `PERF_RECORD_LOST` frame for `lost` dropped samples.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append_lost(
    head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize, lost: u64) -> i32 {
    if head.is_null() || tail.is_null() || base.is_null() || ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
    let record = PerfSampleLost {
        header: PerfHeader { typ: PERF_RECORD_LOST, misc: 0, size: SAMPLE_LOST_SZ as u16 },
        id: 0, lost, sample_id: 0,
    };
    append_parts(head, tail, base, ring_size, &record as *const PerfSampleLost as *const u8,
                 SAMPLE_LOST_SZ, ptr::null(), 0, 0)
}
