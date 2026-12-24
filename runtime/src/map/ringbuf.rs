/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! BPF ring protocol over caller-owned preallocated shared memory.
use crate::shm::ring::Ring;
use crate::sys::E2BIG;
pub const BUSY: u32 = 1 << 31;
pub(crate) const DISCARD: u32 = 1 << 30;
pub(crate) const HEADER: usize = 8;
pub(crate) fn record_size(size: usize) -> Result<usize, i64> {
    return_if!(size >= DISCARD as usize, Err(-E2BIG));
    Ring::record_size(HEADER, size).ok_or(-E2BIG)
}
