/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Flat handler slot occupancy table: the `no_std`, no-`alloc` port of the
//! C++ handler-manager find / is-allocated / reserve / publish / clear logic.
//! One byte per fd: `0` free, `1` reserved (initializing), `2` live. Readers
//! only observe `2` as allocated; writers atomically reserve `0 -> 1` before
//! touching payload and publish `2` only after initialization succeeds.

#![forbid(unsafe_code)]
use crate::sys::{EEXIST, ENOSPC};
use core::sync::atomic::{AtomicU8, Ordering::*};
const SLOT_FREE: u8 = 0;
const SLOT_RESERVED: u8 = 1;
const SLOT_LIVE: u8 = 2;

/// Out-of-range or reserved-but-uninitialized fds read as not allocated.
pub fn is_allocated(table: &[AtomicU8], fd: i32) -> i32 {
    table
        .get(fd as usize)
        .is_some_and(|slot| slot.load(Acquire) == SLOT_LIVE) as i32
}

/// Scan in fd order, skipping free slots and writers still initializing payloads.
pub fn next_live(table: &[AtomicU8], start: usize) -> i32 {
    table
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, slot)| slot.load(Acquire) == SLOT_LIVE)
        .map_or(-1, |(fd, _)| fd as i32)
}

/// Lowest free (`0`) slot, or `-1` when no free slot remains.
pub fn find_free(table: &[AtomicU8]) -> i32 {
    table
        .iter()
        .position(|slot| slot.load(Acquire) == SLOT_FREE)
        .map_or(-1, |fd| fd as i32)
}

/// Atomically reserve `fd` (`0 -> 1`) before writing payload: `-ENOSPC` or `-EEXIST`.
pub fn reserve(table: &[AtomicU8], fd: i32) -> i32 {
    let Some(slot) = table.get(fd as usize) else {
        return -ENOSPC as i32;
    };
    slot.compare_exchange(SLOT_FREE, SLOT_RESERVED, AcqRel, Acquire)
        .map_or(-EEXIST as i32, |_| fd)
}

/// Publish a reserved slot after initialization, or clear a live or rolled-back
/// slot. Out-of-range updates are no-ops.
pub fn publish(table: &[AtomicU8], fd: i32, live: bool) {
    if let Some(slot) = table.get(fd as usize) {
        slot.store(if live { SLOT_LIVE } else { SLOT_FREE }, Release);
    }
}
