/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Flat handler slot occupancy table: the `no_std`, no-`alloc` port of the
//! C++ handler-manager find / is-allocated / claim / clear bookkeeping.
//! One byte per fd, `0` unused / `1` allocated, sized by the C++ owner;
//! handler payloads and the long-name spill pool stay on the C++ side, so no
//! pointer or heap state enters this region. Bounds are checked; no panic.

use core::sync::atomic::{AtomicU8, Ordering};
const EEXIST: i32 = 17; // Linux UAPI errno values returned through the C ABI.
const ENOSPC: i32 = 28;

/// Zero the freshly allocated region; the owner sized it to `capacity`.
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_init(table: *mut u8, capacity: u32) {
	unsafe { core::ptr::write_bytes(table, 0u8, capacity as usize) };
}

/// Occupancy byte of `fd`, or `None` outside `[0, capacity)`.
fn slot_byte(table: *mut u8, capacity: u32, fd: i32) -> Option<*mut AtomicU8> {
	(fd >= 0 && (fd as u32) < capacity)
		.then(|| unsafe { table.add(fd as usize).cast::<AtomicU8>() })
}

/// Out-of-range fds read as unused, matching the C++ sentinel behavior.
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_is_allocated(table: *const u8, capacity: u32, fd: i32) -> i32 {
	match slot_byte(table as *mut u8, capacity, fd) {
		Some(p) => (unsafe { (*p).load(Ordering::Acquire) }) as i32,
		None => 0,
	}
}

/// Lowest unused slot, or `-1` when the table is full.
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_find_free(table: *const u8, capacity: u32) -> i32 {
	for fd in 0..capacity as usize {
		if unsafe { (*table.add(fd).cast::<AtomicU8>()).load(Ordering::Acquire) } == 0 {
			return fd as i32;
		}
	}
	-1
}

/// Claim `fd`: `-ENOSPC` outside the table, `-EEXIST` on an occupied slot.
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_mark_allocated(table: *mut u8, capacity: u32, fd: i32) -> i32 {
	let Some(p) = slot_byte(table, capacity, fd) else { return -ENOSPC; };
	if unsafe { (*p).compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) }.is_err() {
		return -EEXIST;
	}
	fd
}

/// Out-of-range clears are no-ops, matching `clear_id_at` on the C++ side.
#[no_mangle]
pub extern "C" fn bpftime_rs_handler_table_clear(table: *mut u8, capacity: u32, fd: i32) {
	if let Some(p) = slot_byte(table, capacity, fd) {
		unsafe { (*p).store(0, Ordering::Release) };
	}
}
