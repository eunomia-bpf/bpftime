/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Software perf ring over caller-owned preallocated shared memory.
use crate::shm::atomic::{load64, store64};
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
const E2BIG: i32 = 7;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const PERF_RECORD_LOST: u32 = 2; // software perf records (linux/perf_event.h)
const PERF_RECORD_SAMPLE: u32 = 9;
const ALIGN: usize = 8;
const SAMPLE_RAW_SZ: usize = 12;
const SAMPLE_LOST_SZ: usize = 32;
// perf_sample_raw is the 8-byte perf_event_header plus its 4-byte payload size.
const MAX_PAYLOAD: usize = u16::MAX as usize - SAMPLE_RAW_SZ - (ALIGN - 1);

#[repr(C)] struct PerfHeader { typ: u32, misc: u16, size: u16 }
#[repr(C)] struct PerfSampleRaw { header: PerfHeader, payload_size: u32 }
#[repr(C)] struct PerfSampleLost { header: PerfHeader, id: u64, lost: u64, sample_id: u64 }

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


/// Publish geometry into the `perf_event_mmap_page` header.
pub(crate) unsafe fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64, data_size: *mut u64, page_size: u64, ring_size: u64) -> i32 {
    if data_offset.is_null() || data_size.is_null() || ring_size == 0
        || !ring_size.is_power_of_two() { return -EINVAL; }
    store64(data_offset, page_size);
    store64(data_size, ring_size);
    0
}

/// Whether the consumer has an unread record.
pub(crate) unsafe fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64, data_tail: *const u64) -> u8 {
    if data_head.is_null() || data_tail.is_null() { return 0; }
    u8::from(load64(data_head) != load64(data_tail))
}

/// Append a `PERF_RECORD_SAMPLE` of `size` payload bytes. 0, or -E2BIG/-ENOSPC
/// /-EINVAL.
pub(crate) unsafe fn bpftime_rs_perf_ring_append(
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
pub(crate) unsafe fn bpftime_rs_perf_ring_append_lost(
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

/// Validate a mapping containing one metadata page and a power-of-two data area.
pub(crate) fn bpftime_rs_perf_buf_validate(buffer_size: usize, page_size: usize) -> i32 {
    if buffer_size <= page_size || !(buffer_size - page_size).is_power_of_two() { return -EINVAL; }
    0
}

/// Flush pending loss records, append one sample, and account for a full ring.
/// A null `head` represents an unmapped ring; only payload validation is then
/// observable. Non-null arguments describe an initialized ring and loss counter.
pub(crate) unsafe fn bpftime_rs_perf_buf_output(
    head: *mut u64, tail: *const u64, base: *mut u8, ring_size: usize,
    lost_records: *mut u64, buf: *const u8, size: usize) -> i32 {
    if size > MAX_PAYLOAD { return -E2BIG; }
    if head.is_null() { return 0; }
    let lost = &*lost_records.cast::<AtomicU64>();
    let pending = lost.load(Ordering::Acquire);
    if pending > 0 && bpftime_rs_perf_ring_append_lost(head, tail, base, ring_size, pending) == 0 {
        lost.fetch_sub(pending, Ordering::AcqRel);
    }
    let rc = bpftime_rs_perf_ring_append(head, tail, base, ring_size, buf, size);
    if rc == -E2BIG { return -E2BIG; }
    // Other append failures mean a full ring and become one dropped sample.
    if rc != 0 { lost.fetch_add(1, Ordering::Relaxed); }
    0
}
