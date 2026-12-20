/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Software perf ring over caller-owned preallocated shared memory.
use crate::shm::{
    atomic::{load64, store64},
    ring::{Ring, Wrap, E2BIG, EINVAL},
};
use core::{mem::size_of, ptr};
const PERF_RECORD_LOST: u32 = 2; // software perf records (linux/perf_event.h)
const PERF_RECORD_SAMPLE: u32 = 9;
const SAMPLE_RAW_SZ: usize = size_of::<PerfSampleRaw>();

#[repr(C)]
struct PerfHeader {
    typ: u32,
    misc: u16,
    size: u16,
}
#[repr(C)]
struct PerfSampleRaw {
    header: PerfHeader,
    payload_size: u32,
}
#[repr(C)]
struct PerfSampleLost {
    header: PerfHeader,
    id: u64,
    lost: u64,
    sample_id: u64,
}

unsafe fn append<T>(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    capacity: usize,
    make_header: impl FnOnce(u16) -> T,
    buf: *const u8,
    size: usize,
) -> i32 {
    let Some(ring) = Ring::new(base, tail, head, capacity) else {
        return -EINVAL;
    };
    if size > 0 && buf.is_null() {
        return -EINVAL;
    }
    let Some(len) = Ring::record_size(size_of::<T>(), size) else {
        return -E2BIG;
    };
    let Ok(header_size) = u16::try_from(len) else {
        return -E2BIG;
    };
    let pos = load64(head);
    let slot = match ring.reserve(pos, load64(tail), len, Wrap::Split) {
        Ok(slot) => slot,
        Err(e) => return e,
    };
    let header = make_header(header_size);
    ring.write(base, pos, ptr::from_ref(&header).cast(), size_of::<T>());
    if size > 0 {
        ring.write(base, pos + size_of::<T>() as u64, buf, size);
    }
    store64(head, slot.end);
    0
}

/// Publish geometry into the `perf_event_mmap_page` header.
pub(crate) unsafe fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64,
    data_size: *mut u64,
    page_size: u64,
    ring_size: u64,
) -> i32 {
    if data_offset.is_null() || data_size.is_null() || !ring_size.is_power_of_two() {
        return -EINVAL;
    }
    store64(data_offset, page_size);
    store64(data_size, ring_size);
    0
}

/// Whether the consumer has an unread record.
pub(crate) unsafe fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64,
    data_tail: *const u64,
) -> u8 {
    if data_head.is_null() || data_tail.is_null() {
        return 0;
    }
    u8::from(load64(data_head) != load64(data_tail))
}

/// Append a `PERF_RECORD_SAMPLE` of `size` payload bytes. 0, or -E2BIG/-ENOSPC
/// /-EINVAL.
pub(crate) unsafe fn bpftime_rs_perf_ring_append(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    buf: *const u8,
    size: usize,
) -> i32 {
    append(
        head,
        tail,
        base,
        ring_size,
        |len| PerfSampleRaw {
            header: PerfHeader {
                typ: PERF_RECORD_SAMPLE,
                misc: 0,
                size: len,
            },
            payload_size: (len as usize - SAMPLE_RAW_SZ) as u32,
        },
        buf,
        size,
    )
}

/// Append a `PERF_RECORD_LOST` frame for `lost` dropped samples.
pub(crate) unsafe fn bpftime_rs_perf_ring_append_lost(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    lost: u64,
) -> i32 {
    append(
        head,
        tail,
        base,
        ring_size,
        |len| PerfSampleLost {
            header: PerfHeader {
                typ: PERF_RECORD_LOST,
                misc: 0,
                size: len,
            },
            id: 0,
            lost,
            sample_id: 0,
        },
        ptr::null(),
        0,
    )
}

#[test]
fn split_sample_preserves_slack_and_wraps_the_raw_size() {
    let mut data = [0u8; 32];
    let (mut head, tail) = (24, 24);
    let buf = [1, 2, 3, 4];
    let mut append = || unsafe {
        bpftime_rs_perf_ring_append(&mut head, &tail, data.as_mut_ptr(), 32, buf.as_ptr(), 4)
    };
    assert_eq!(append(), 0);
    assert_eq!(append(), -crate::shm::ring::ENOSPC);
    assert_eq!(head, 40);
    assert_eq!(data[24..28], PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(data[..4], 4u32.to_ne_bytes());
    assert_eq!(data[4..8], buf);
}
