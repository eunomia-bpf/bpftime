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

/// Non-perf links may target an ifindex. Never interpret it as a descriptor.
pub fn link_valid(
    prog: u32,
    perf: Option<u32>,
    is_prog: impl Fn(i32) -> bool,
    is_perf: impl Fn(i32) -> bool,
) -> bool {
    i32::try_from(prog).is_ok_and(is_prog)
        && perf.is_none_or(|fd| i32::try_from(fd).is_ok_and(is_perf))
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

/// Standalone descriptors count down from the end, excluding stdio.
/// Match is_allocated: only published handlers count. A concurrent
/// reservation still loses at the atomic claim, without overwriting it.
pub fn standalone_slot(table: &[AtomicU8]) -> i32 {
    table
        .iter()
        .rposition(|slot| slot.load(Acquire) != SLOT_LIVE)
        .filter(|&fd| fd >= 3)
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
