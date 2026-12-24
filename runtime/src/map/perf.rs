/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Software perf ring over caller-owned preallocated shared memory.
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
