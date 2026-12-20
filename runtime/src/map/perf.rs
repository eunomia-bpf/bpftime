/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Software perf ring over caller-owned preallocated shared memory.
#![forbid(unsafe_code)]
use crate::sys::E2BIG;
use core::sync::atomic::{AtomicU64, Ordering::*};

const PERF_RECORD_LOST: u32 = 2; // software perf records (linux/perf_event.h)
pub(crate) const PERF_RECORD_SAMPLE: u32 = 9;

#[repr(C)]
struct PerfHeader {
    typ: u32,
    misc: u16,
    size: u16,
}
#[repr(C)]
pub(crate) struct PerfSampleRaw {
    header: PerfHeader,
    payload_size: u32,
}
#[repr(C)]
pub(crate) struct PerfSampleLost {
    header: PerfHeader,
    id: u64,
    lost: u64,
    sample_id: u64,
}

pub(crate) fn sample(size: u16) -> PerfSampleRaw {
    PerfSampleRaw {
        header: PerfHeader {
            typ: PERF_RECORD_SAMPLE,
            misc: 0,
            size,
        },
        payload_size: u32::from(size).saturating_sub(core::mem::size_of::<PerfSampleRaw>() as u32),
    }
}

pub(crate) fn lost(size: u16, lost: u64) -> PerfSampleLost {
    PerfSampleLost {
        header: PerfHeader {
            typ: PERF_RECORD_LOST,
            misc: 0,
            size,
        },
        id: 0,
        lost,
        sample_id: 0,
    }
}

/// A live mapping cannot grow or relocate under its consumers. Smaller
/// requests reuse the full ring, even if the requested length is not aligned.
pub(crate) fn valid_mapping(page: usize, requested: usize, mapped: usize) -> bool {
    if mapped > page {
        requested <= mapped
    } else {
        requested.saturating_sub(page).is_power_of_two()
    }
}

/// The producer holds the write lock, but competing producers can still
/// report contention. Subtract only the losses we successfully published.
pub(crate) fn flush_lost(lost: &AtomicU64, report: impl FnOnce(u64) -> i32) {
    let pending = lost.load(Acquire);
    if pending != 0 && report(pending) == 0 {
        lost.fetch_sub(pending, AcqRel);
    }
}

/// Oversize is a caller error. Other failures count as dropped samples.
pub(crate) fn sample_result(lost: &AtomicU64, rc: i32) -> i32 {
    if rc == -E2BIG as i32 {
        return rc;
    }
    if rc != 0 {
        lost.fetch_add(1, Relaxed);
    }
    0
}
