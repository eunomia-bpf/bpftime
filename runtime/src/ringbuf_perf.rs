//! BPF and perf ring protocols over mapped atomic words.
use core::{ffi::c_void, ptr, sync::atomic::{AtomicU32, AtomicU64}};
use crate::shm_atomic::{ShmView, ShmWords};
const EINVAL: i32 = 22;
/// Consumer callback for [`bpftime_rs_ringbuf_fetch`]; negative stops draining.
pub type RingbufFetchCb =
    extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;


#[forbid(unsafe_code)]
mod core_safe {
use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use crate::shm_atomic::{ShmView, ShmWords};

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

use super::RingbufFetchCb;
fn load64(p: &AtomicU64) -> u64 { p.load(Ordering::Acquire) }
fn store64(p: &AtomicU64, v: u64) { p.store(v, Ordering::Release); }
/// libbpf `roundup_len()`: strip the header bits and round up to 8 bytes.
fn roundup_len(len: u32) -> u64 {
    ((len & !HEADER_BITS) as u64 + HDR_SZ as u64 + (ALIGN - 1) as u64) & !((ALIGN - 1) as u64)
}

/// Copy `n` bytes at ring `offset`, splitting once on a power-of-two wrap.
fn write_wrapped(base: &ShmView, ring_size: usize, offset: u64, src: &[u8]) -> bool {
    let start = (offset as usize) & (ring_size - 1);
    let first = src.len().min(ring_size - start);
    let Some((a, b)) = src.split_at_checked(first) else { return false; };
    base.write_bytes(start, a) && base.write_bytes(0, b)
}

/// Append a possibly two-part perf record; the one-byte slack keeps head==tail
/// meaning "empty".
fn append_parts(head: &AtomicU64, tail: &AtomicU64, base: &ShmView, ring_size: usize,
                       first: &[u8], second: &[u8], padding: usize) -> i32 {
    let record_size = match first.len().checked_add(second.len())
        .and_then(|v| v.checked_add(padding)) { Some(v) => v, None => return -EINVAL };
    if record_size > ring_size { return -ENOSPC; }
    let (h, t) = (load64(head), load64(tail));
    if h < t { return -EINVAL; }
    let used = (h - t) as usize;
    if used >= ring_size || ring_size - used <= record_size { return -ENOSPC; }
    if !write_wrapped(base, ring_size, h, first) { return -EINVAL; }
    if !second.is_empty() {
        let off = match h.checked_add(first.len() as u64) { Some(v) => v, None => return -EINVAL };
        if !write_wrapped(base, ring_size, off, second) { return -EINVAL; }
    }
    let new_head = match h.checked_add(record_size as u64) { Some(v) => v, None => return -EINVAL };
    store64(head, new_head);
    0
}

// --- BPF ring buffer (BPF_MAP_TYPE_RINGBUF) -------------------------------

/// `bpf_ringbuf_query()` lock-free reads; flags: 0 avail, 1 size, 2 consumer,
/// 3 producer, unknown -> 0.
pub(super) fn bpftime_rs_ringbuf_query(
    consumer_pos: &AtomicU64, producer_pos: &AtomicU64, max_ent: u32, flags: u64) -> u64 {
    if max_ent == 0 { return 0; }
    match flags {
        0 => {
            let cons = load64(consumer_pos);
            load64(producer_pos).wrapping_sub(cons)
        },
        1 => max_ent as u64,
        2 => load64(consumer_pos),
        3 => load64(producer_pos),
        _ => 0,
    }
}

/// Whether the oldest published record is ready for a consumer.
pub(super) fn bpftime_rs_ringbuf_has_data(
    data: &ShmWords<'_, AtomicU32>, consumer_pos: &AtomicU64, producer_pos: &AtomicU64, max_ent: u32) -> u8 {
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() { return 0; }
    let cons = load64(consumer_pos);
    if cons % 4 != 0 || cons >= load64(producer_pos) { return 0; }
    let off = (cons as usize) & (cap - 1);
    u8::from((match data.get(off / 4) { Some(w) => w.load(Ordering::Acquire), None => return 0 }) & BUSY_BIT == 0)
}

/// Reserve `size` payload bytes; the caller holds the cross-process reserve
/// lock. Null on failure with a negative errno in `err_out` when non-null.
pub(super) fn bpftime_rs_ringbuf_reserve(
    data: &ShmWords<'_, AtomicU32>, consumer_pos: &AtomicU64, producer_pos: &AtomicU64, max_ent: u32,
    size: usize, fd: i32) -> Result<*mut u8, i32> {
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() { return Err(-EINVAL); }
    if size & (HEADER_BITS as usize) != 0 { return Err(-E2BIG); }
    let total = match size.checked_add(HDR_SZ).and_then(|v| v.checked_add(ALIGN - 1))
        .map(|v| v & !(ALIGN - 1)) { Some(v) if v <= cap => v, _ => return Err(-E2BIG) };
    let (cons, prod) = (load64(consumer_pos), load64(producer_pos));
    if prod % 4 != 0 { return Err(-EINVAL); }
    let off = (prod as usize) & (cap - 1);
    // A record crossing the end stays contiguous: write a DISCARD padding
    // header for the tail and restart the real record on the next lap.
    let need_padding = off.checked_add(total).map_or(true, |end| end > cap);
    let record_pos = if need_padding {
        match (prod as usize).checked_sub(off).and_then(|v| v.checked_add(cap)) {
            Some(v) => v as u64, None => return Err(-ENOSPC),
        }
    } else { prod };
    if record_pos < cons || (record_pos - cons) as usize + total > cap
        || (record_pos as usize).checked_add(total).is_none() { return Err(-ENOSPC); }
    let header_off = if need_padding {
        let pad_len = match cap.checked_sub(off).and_then(|v| v.checked_sub(HDR_SZ)) {
            Some(v) => v as u32, None => return Err(-ENOSPC),
        };
        data.get(off / 4 + 1).ok_or(-EINVAL)?.store(fd as u32, Ordering::Relaxed);
        data.get(off / 4).ok_or(-EINVAL)?.store(pad_len | DISCARD_BIT, Ordering::Release);
        0
    } else { off };
    data.get(header_off / 4 + 1).ok_or(-EINVAL)?.store(fd as u32, Ordering::Relaxed);
    // Publish the BUSY header before advancing producer_pos, so a producer
    // killed mid-reserve leaves a recoverable ring for the next lock owner.
    data.get(header_off / 4).ok_or(-EINVAL)?.store(size as u32 | BUSY_BIT, Ordering::Release);
    store64(producer_pos, record_pos + total as u64);
    Ok(data.ptr((header_off + HDR_SZ) / 4).cast())
}

/// Commit or discard a reserved record by clearing its BUSY header bit.
/// # Safety: `sample` came from [`bpftime_rs_ringbuf_reserve`] of this ring.
pub(super) fn bpftime_rs_ringbuf_submit(
    data: &ShmWords<'_, AtomicU32>, max_ent: u32, sample: *const u8, discard: u8) -> i32 {
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() { return -EINVAL; }
    let diff = match (sample as usize).checked_sub(data.ptr(0) as usize) {
        Some(d) if d % 4 == 0 && (HDR_SZ..=cap).contains(&d) => d, _ => return -EINVAL,
    };
    let Some(len_ptr) = data.get(((cap + diff - HDR_SZ) & (cap - 1)) / 4) else { return -EINVAL; };
    let mut new_len = len_ptr.load(Ordering::Acquire) & !BUSY_BIT;
    if discard != 0 { new_len |= DISCARD_BIT; }
    len_ptr.swap(new_len, Ordering::AcqRel);
    0
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
pub(super) fn bpftime_rs_ringbuf_fetch(
    data: &ShmWords<'_, AtomicU32>, producer_pos: &AtomicU64, consumer_pos: &AtomicU64, max_ent: u32,
    cb: Option<RingbufFetchCb>, ctx: *mut c_void) -> i32 {
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() { return -EINVAL; }
    let callback = match cb { Some(f) => f, None => return -EINVAL };
    let (mask, mut cons, mut cnt) = (cap - 1, load64(consumer_pos), 0i64);
    if cons % 4 != 0 { return 0; }
    loop {
        let mut got_new_data = false;
        let prod = load64(producer_pos);
        while cons < prod {
            let off = (cons as usize) & mask;
            let len = match data.get(off / 4) { Some(w) => w.load(Ordering::Acquire), None => return cnt as i32 };
            if len & BUSY_BIT != 0 { return cnt as i32; }
            got_new_data = true;
            let step = roundup_len(len);
            cons = match cons.checked_add(step) { Some(v) => v, None => return cnt as i32 };
            if len & DISCARD_BIT == 0 {
                let sample_off = match off.checked_add(HDR_SZ) {
                    Some(v) if v <= cap => v, _ => return cnt as i32,
                };
                let rc = callback(ctx, data.ptr(sample_off / 4).cast::<c_void>(),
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
pub(super) fn bpftime_rs_perf_ring_init(
    data_offset: &AtomicU64, data_size: &AtomicU64, page_size: u64, ring_size: u64) -> i32 {
    if ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
    store64(data_offset, page_size);
    store64(data_size, ring_size);
    0
}

/// Whether the consumer has an unread record.
pub(super) fn bpftime_rs_perf_ring_has_data(
    data_head: &AtomicU64, data_tail: &AtomicU64) -> u8 {

    u8::from(load64(data_head) != load64(data_tail))
}

/// Append a `PERF_RECORD_SAMPLE` of `size` payload bytes. 0, or -E2BIG/-ENOSPC
/// /-EINVAL.
pub(super) fn bpftime_rs_perf_ring_append(
    head: &AtomicU64, tail: &AtomicU64, base: &ShmView, ring_size: usize,
    buf: &[u8], size: usize) -> i32 {
    if ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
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
    let mut raw = [0u8; SAMPLE_RAW_SZ];
    for (dst, src) in raw.iter_mut().zip(PERF_RECORD_SAMPLE.to_ne_bytes().into_iter().chain(0u16.to_ne_bytes()).chain(header_size.to_ne_bytes()).chain(payload_size.to_ne_bytes())) { *dst = src; }
    append_parts(head, tail, base, ring_size, &raw, buf, record_size - SAMPLE_RAW_SZ - size)
}

/// Append a `PERF_RECORD_LOST` frame for `lost` dropped samples.
pub(super) fn bpftime_rs_perf_ring_append_lost(
    head: &AtomicU64, tail: &AtomicU64, base: &ShmView, ring_size: usize, lost: u64) -> i32 {
    if ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
    let mut record = [0u8; SAMPLE_LOST_SZ];
    for (dst, src) in record.iter_mut().zip(PERF_RECORD_LOST.to_ne_bytes().into_iter().chain(0u16.to_ne_bytes()).chain((SAMPLE_LOST_SZ as u16).to_ne_bytes()).chain(0u64.to_ne_bytes()).chain(lost.to_ne_bytes()).chain(0u64.to_ne_bytes())) { *dst = src; }
    append_parts(head, tail, base, ring_size, &record, &[], 0)
}

}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_query(
    consumer_pos: *const u64, producer_pos: *const u64, max_ent: u32, flags: u64) -> u64 {
    let consumer_pos = if consumer_pos.is_null() { return 0; } else { AtomicU64::from_ptr(consumer_pos as *mut u64) };
    let producer_pos = if producer_pos.is_null() { return 0; } else { AtomicU64::from_ptr(producer_pos as *mut u64) };
    core_safe::bpftime_rs_ringbuf_query(consumer_pos, producer_pos, max_ent, flags)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_has_data(
    data: *const u8, consumer_pos: *const u64, producer_pos: *const u64, max_ent: u32) -> u8 {
    let Some(data) = ShmWords::new(data as *mut AtomicU32, max_ent as usize / 4) else { return 0; };
    let consumer_pos = if consumer_pos.is_null() { return 0; } else { AtomicU64::from_ptr(consumer_pos as *mut u64) };
    let producer_pos = if producer_pos.is_null() { return 0; } else { AtomicU64::from_ptr(producer_pos as *mut u64) };
    core_safe::bpftime_rs_ringbuf_has_data(&data, consumer_pos, producer_pos, max_ent)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_reserve(
    data: *mut u8, consumer_pos: *const u64, producer_pos: *mut u64, max_ent: u32,
    size: usize, fd: i32, err_out: *mut i32) -> *mut u8 {
    let fail = |rc| { if !err_out.is_null() { err_out.write(rc); } ptr::null_mut() };
    let Some(data) = ShmWords::new(data as *mut AtomicU32, max_ent as usize / 4) else { return fail(-EINVAL); };
    let consumer_pos = if consumer_pos.is_null() { return fail(-EINVAL); } else { AtomicU64::from_ptr(consumer_pos as *mut u64) };
    let producer_pos = if producer_pos.is_null() { return fail(-EINVAL); } else { AtomicU64::from_ptr(producer_pos as *mut u64) };
    match core_safe::bpftime_rs_ringbuf_reserve(&data, consumer_pos, producer_pos, max_ent, size, fd) { Ok(p) => p, Err(rc) => fail(rc) }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_submit(
    data: *mut u8, max_ent: u32, sample: *const u8, discard: u8) -> i32 {
    let Some(data) = ShmWords::new(data as *mut AtomicU32, max_ent as usize / 4) else { return -EINVAL; };
    core_safe::bpftime_rs_ringbuf_submit(&data, max_ent, sample, discard)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_fetch(
    data: *const u8, producer_pos: *const u64, consumer_pos: *mut u64, max_ent: u32,
    cb: Option<RingbufFetchCb>, ctx: *mut c_void) -> i32 {
    let Some(data) = ShmWords::new(data as *mut AtomicU32, max_ent as usize / 4) else { return -EINVAL; };
    let producer_pos = if producer_pos.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(producer_pos as *mut u64) };
    let consumer_pos = if consumer_pos.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(consumer_pos as *mut u64) };
    core_safe::bpftime_rs_ringbuf_fetch(&data, producer_pos, consumer_pos, max_ent, cb, ctx)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64, data_size: *mut u64, page_size: u64, ring_size: u64) -> i32 {
    let data_offset = if data_offset.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(data_offset as *mut u64) };
    let data_size = if data_size.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(data_size as *mut u64) };
    core_safe::bpftime_rs_perf_ring_init(data_offset, data_size, page_size, ring_size)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64, data_tail: *const u64) -> u8 {
    let data_head = if data_head.is_null() { return 0; } else { AtomicU64::from_ptr(data_head as *mut u64) };
    let data_tail = if data_tail.is_null() { return 0; } else { AtomicU64::from_ptr(data_tail as *mut u64) };
    core_safe::bpftime_rs_perf_ring_has_data(data_head, data_tail)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append(
    head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize,
    buf: *const u8, size: usize) -> i32 {
    let head = if head.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(head as *mut u64) };
    let tail = if tail.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(tail as *mut u64) };
    let Some(base) = ShmView::new(base as *mut u8, ring_size) else { return -EINVAL; };
    if size > 0 && buf.is_null() { return -EINVAL; }
    let buf = if size == 0 { &[] } else { core::slice::from_raw_parts(buf, size) };
    core_safe::bpftime_rs_perf_ring_append(head, tail, &base, ring_size, buf, size)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append_lost(
    head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize, lost: u64) -> i32 {
    let head = if head.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(head as *mut u64) };
    let tail = if tail.is_null() { return -EINVAL; } else { AtomicU64::from_ptr(tail as *mut u64) };
    let Some(base) = ShmView::new(base as *mut u8, ring_size) else { return -EINVAL; };
    core_safe::bpftime_rs_perf_ring_append_lost(head, tail, &base, ring_size, lost)
}
