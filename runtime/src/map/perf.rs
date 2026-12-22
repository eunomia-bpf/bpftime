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
struct Header(u32, u16, u16);
#[repr(C)]
pub(crate) struct PerfSampleRaw(Header, u32);
#[repr(C)]
pub(crate) struct Lost(Header, u64, u64, u64);
pub(crate) fn sample(size: u16) -> PerfSampleRaw {
    let payload = u32::from(size).saturating_sub(size_of::<PerfSampleRaw>() as u32);
    PerfSampleRaw(Header(PERF_RECORD_SAMPLE, 0, size), payload)
}
pub(crate) fn lost(size: u16, lost: u64) -> Lost {
    Lost(Header(PERF_RECORD_LOST, 0, size), 0, lost, 0)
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
    return_if!(rc == -E2BIG as i32, rc);
    if rc != 0 {
        lost.fetch_add(1, Relaxed);
    }
    0
}
