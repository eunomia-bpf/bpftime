/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! BPF ring protocol over caller-owned preallocated shared memory.
#![forbid(unsafe_code)]
use crate::shm::ring::Ring;
use crate::sys::E2BIG;
pub const BUSY: u32 = 1 << 31;
pub const DISCARD: u32 = 1 << 30;
pub const HEADER: usize = 8;
pub fn record_size(size: usize) -> Result<usize, i64> {
    return_if!(size >= DISCARD as usize, Err(-E2BIG));
    Ring::record_size(HEADER, size).ok_or(-E2BIG)
}
pub fn ring(data: *const u8, tail: *const u64, head: *const u64, size: u32) -> Option<Ring> {
    let cap = size as usize;
    (data as usize).checked_add(cap)?;
    return_if!(
        !data.cast::<u32>().is_aligned()
            || !tail.is_aligned()
            || !head.is_aligned()
            || cap < HEADER,
        None
    );
    Ring::new(data, tail, head, cap)
}
