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

use core::sync::atomic::{AtomicU8, Ordering};
const EEXIST: i32 = 17; // Linux UAPI errno values returned through the C ABI.
const ENOSPC: i32 = 28;
const SLOT_FREE: u8 = 0;
const SLOT_RESERVED: u8 = 1;
const SLOT_LIVE: u8 = 2;

/// Zero the freshly allocated region; the owner sized it to `capacity`.
pub(crate) fn bpftime_rs_handler_table_init(table: *mut u8, capacity: u32) {
    unsafe { core::ptr::write_bytes(table, SLOT_FREE, capacity as usize) };
}

/// Occupancy byte of `fd`, or `None` outside `[0, capacity)`.
fn slot_byte(table: *mut u8, capacity: u32, fd: i32) -> Option<*mut AtomicU8> {
    (fd >= 0 && (fd as u32) < capacity)
        .then(|| unsafe { table.add(fd as usize).cast::<AtomicU8>() })
}

/// Out-of-range or reserved-but-uninitialized fds read as not allocated.
pub(crate) fn bpftime_rs_handler_table_is_allocated(
    table: *const u8,
    capacity: u32,
    fd: i32,
) -> i32 {
    match slot_byte(table as *mut u8, capacity, fd) {
        Some(p) => (unsafe { (*p).load(Ordering::Acquire) } == SLOT_LIVE) as i32,
        None => 0,
    }
}

/// Lowest free (`0`) slot, or `-1` when no free slot remains.
pub(crate) fn bpftime_rs_handler_table_find_free(table: *const u8, capacity: u32) -> i32 {
    for fd in 0..capacity as usize {
        if unsafe { (*table.add(fd).cast::<AtomicU8>()).load(Ordering::Acquire) } == SLOT_FREE {
            return fd as i32;
        }
    }
    -1
}

/// Atomically reserve `fd` (`0 -> 1`) before writing payload: `-ENOSPC` or `-EEXIST`.
pub(crate) fn bpftime_rs_handler_table_reserve(table: *mut u8, capacity: u32, fd: i32) -> i32 {
    let Some(p) = slot_byte(table, capacity, fd) else {
        return -ENOSPC;
    };
    if unsafe {
        (*p).compare_exchange(
            SLOT_FREE,
            SLOT_RESERVED,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
    }
    .is_err()
    {
        return -EEXIST;
    }
    fd
}

/// Publish a previously reserved slot as live (`2`) after initialization succeeds.
pub(crate) fn bpftime_rs_handler_table_publish(table: *mut u8, capacity: u32, fd: i32) {
    if let Some(p) = slot_byte(table, capacity, fd) {
        unsafe { (*p).store(SLOT_LIVE, Ordering::Release) };
    }
}

/// Out-of-range clears are no-ops; releases both live and rolled-back reserved slots.
pub(crate) fn bpftime_rs_handler_table_clear(table: *mut u8, capacity: u32, fd: i32) {
    if let Some(p) = slot_byte(table, capacity, fd) {
        unsafe { (*p).store(SLOT_FREE, Ordering::Release) };
    }
}
