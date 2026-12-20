// SPDX-License-Identifier: MIT
//! Shared perf event state and sample admission.
#![forbid(unsafe_code)]

use super::ring::Ring;
use crate::{
    map::perf,
    sys::{E2BIG, EBUSY, ECANCELED, EINVAL, ENOMEM},
};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

pub fn set_enabled(enabled: &AtomicBool, value: bool) {
    // Publish the sampling configuration to the sampler's acquire load.
    enabled.store(value, Release);
}

/// Include the raw prefix and alignment slack in the 16-bit perf header size.
pub fn record_size<T>(payload: usize) -> Option<u16> {
    u16::try_from(Ring::record_size(size_of::<T>(), payload)?).ok()
}

// File offsets are signed. Zero is valid, including for a module base.
pub fn uprobe_offset_valid(offset: u64) -> bool {
    i64::try_from(offset).is_ok()
}

/// A live ring never moves. Smaller requests reuse the entire mapping.
pub fn mapping(
    page: usize,
    requested: usize,
    current: *mut u8,
    mapped: usize,
    allocate: impl FnOnce(usize) -> *mut u8,
) -> Result<*mut u8, i64> {
    if !current.is_null() {
        return (requested <= mapped).then_some(current).ok_or(-EINVAL);
    }
    let capacity = requested.saturating_sub(page);
    if !capacity.is_power_of_two() || requested > isize::MAX as usize {
        return Err(-EINVAL);
    }
    let base = allocate(capacity);
    (!base.is_null()).then_some(base).ok_or(-ENOMEM)
}

pub fn admit(size: usize, capacity: usize) -> i32 {
    if record_size::<perf::PerfSampleRaw>(size).is_none() {
        return -E2BIG as i32;
    }
    i32::from(capacity != 0)
}

pub fn has_data(head: &AtomicU64, tail: &AtomicU64) -> bool {
    head.load(Acquire) != tail.load(Acquire)
}

pub fn output(
    lost: &AtomicU64,
    locked: bool,
    report: impl FnOnce(u64) -> i32,
    append: impl FnOnce() -> i32,
) -> i32 {
    if !locked {
        lost.fetch_add(1, Relaxed);
        return -EBUSY as i32;
    }
    perf::flush_lost(lost, report);
    perf::sample_result(lost, append())
}

// Native payloads have different inline capacities but share a spill pool.
pub fn create(
    ty: i32,
    custom: bool,
    len: usize,
    offset: u64,
    spill: impl FnOnce() -> i32,
    install: impl FnOnce(i32) -> i32,
    release: impl FnOnce(i32),
) -> i32 {
    let module = !custom && !matches!(ty, 8 | 9);
    if module && ty >= 6 && !uprobe_offset_valid(offset) {
        return -EINVAL as i32;
    }
    let capacity = if module { 160 } else { 128 };
    let idx = if len < capacity {
        -1
    } else {
        let idx = spill();
        if idx < 0 {
            return idx;
        }
        idx
    };
    let rc = install(idx);
    // After installation, reset owns the spill cell and may already
    // have handed it to another event. Only undo a private reservation.
    if rc == -ECANCELED {
        return -EBUSY as i32;
    }
    if rc < 0 && idx >= 0 {
        release(idx);
    }
    rc
}

#[test]
fn spill_cleanup_depends_on_ownership_transfer() {
    for (status, expected, cleanup) in [
        (-ECANCELED, -EBUSY as i32, false),
        (-EBUSY as i32, -EBUSY as i32, true),
    ] {
        let mut released = false;
        let rc = create(
            0,
            true,
            128,
            0,
            || 3,
            |_| status,
            |idx| {
                assert_eq!(idx, 3);
                released = true;
            },
        );
        assert_eq!((rc, released), (expected, cleanup));
    }
}
