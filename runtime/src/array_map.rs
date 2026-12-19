/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Generic userspace array maps over one flat preallocated byte slice.
//!
//! One implementation backs all five fixed-slot CPU map types:
//! - `BPF_MAP_TYPE_ARRAY` and `BPF_MAP_TYPE_ARRAY_OF_MAPS`: dense byte array,
//! - `BPF_MAP_TYPE_PERCPU_ARRAY`: the same array with a possible-CPU stride,
//! - `BPF_MAP_TYPE_PROG_ARRAY` and `BPF_MAP_TYPE_PERF_EVENT_ARRAY`: dense
//!   four-byte signed slot arrays (invalid slot `-1`).
//!
//! All functions take raw pointers into shared memory, validate every bound
//! explicitly, and never panic. Error codes mirror the Linux UAPI values on
//! every supported target.

use crate::shm_atomic::{checked_mul_add, align_up};
use core::sync::atomic::{AtomicI32, Ordering};

const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const E2BIG: i64 = 7;

const BPF_ANY: u64 = 0;
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;

/// Size returned when a geometry overflows `usize`; callers treat it as
/// allocation failure.
const INVALID_SIZE: u64 = u64::MAX;

/// Read a four-byte array key. A null key yields `u32::MAX`, which is out of
/// range for every real map and therefore restarts key iteration at zero.
unsafe fn read_key(key: *const u8) -> u32 {
    if key.is_null() {
        u32::MAX
    } else {
        key.cast::<u32>().read_unaligned()
    }
}

/// Kernel `check_update_flags` semantics: only the low 32 bits are validated
/// (the high bits carry private bpftime operations); BPF_ANY/NOEXIST/EXIST.
fn update_flags_valid(flags: u64) -> bool {
    matches!(flags & 0xFFFF_FFFF, BPF_ANY | BPF_NOEXIST | BPF_EXIST)
}

/// Dense `array_map_get_next_key`: null/out-of-range keys restart at zero,
/// only the last index reports `-ENOENT`, empty slots are still visited.
unsafe fn dense_next_key(max_entries: u32, key: *const u8, next_key: *mut u8) -> i32 {
    if next_key.is_null() || max_entries == 0 {
        return -EINVAL as i32;
    }
    let index = read_key(key);
    if index >= max_entries {
        next_key.cast::<u32>().write_unaligned(0);
        return 0;
    }
    if index == max_entries - 1 {
        return -ENOENT as i32;
    }
    next_key
        .cast::<u32>()
        .write_unaligned(index.wrapping_add(1));
    0
}

/// Byte offset of element `index`, or `None` on overflow.
unsafe fn element_offset(index: u32, value_size: usize) -> Option<usize> {
    checked_mul_add(index as usize, value_size, 0)
}

// ---------------------------------------------------------------------------
// BPF_MAP_TYPE_ARRAY (+ four-byte ARRAY_OF_MAPS storage)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_required_bytes(
    value_size: u32,
    max_entries: u32,
) -> u64 {
    match checked_mul_add(max_entries as usize, value_size as usize, 0) {
        Some(size) => size as u64,
        None => INVALID_SIZE,
    }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_lookup(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
) -> *mut u8 {
    if data.is_null() {
        return core::ptr::null_mut();
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return core::ptr::null_mut();
    }
    let offset = match unsafe { element_offset(index, value_size) } {
        Some(v) => v,
        None => return core::ptr::null_mut(),
    };
    unsafe { data.add(offset) }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_update(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if data.is_null() || value.is_null() || key.is_null() {
        return -EINVAL;
    }
    if !update_flags_valid(flags) {
        return -EINVAL;
    }
    let index = unsafe { read_key(key) };
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return -EEXIST;
    }
    if index >= max_entries {
        return -E2BIG;
    }
    let offset = match unsafe { element_offset(index, value_size) } {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, data.add(offset), value_size) };
    0
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_next_key(
    max_entries: u32,
    key: *const u8,
    next_key: *mut u8,
) -> i32 {
    unsafe { dense_next_key(max_entries, key, next_key) }
}

// ---------------------------------------------------------------------------
// BPF_MAP_TYPE_PERCPU_ARRAY: layout is [index][cpu slot] with an 8-byte
// stride, the same layout the bpf syscall uses for per-CPU values.
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_stride(value_size: u32) -> usize {
    // align_up cannot fail for align 8 and a u32-sized value.
    align_up(value_size as usize, 8).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_required_bytes(
    max_entries: u32,
    slot_count: u32,
    stride: usize,
) -> u64 {
    let slots = match checked_mul_add(max_entries as usize, slot_count as usize, 0) {
        Some(v) => v,
        None => return INVALID_SIZE,
    };
    match checked_mul_add(slots, stride, 0) {
        Some(size) => size as u64,
        None => INVALID_SIZE,
    }
}

unsafe fn percpu_slot(
    data: *mut u8,
    stride: usize,
    slot_count: u32,
    index: u32,
    cpu: u32,
) -> Option<*mut u8> {
    let linear = checked_mul_add(index as usize, slot_count as usize, cpu as usize)?;
    let offset = checked_mul_add(linear, stride, 0)?;
    Some(data.add(offset))
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    err_out: *mut i32,
) -> *mut u8 {
    let fail = |code: i32| {
        if !err_out.is_null() {
            unsafe { err_out.write(code) };
        }
        core::ptr::null_mut()
    };
    // Validate the key and the CPU index before touching the backing slice:
    // a zero-CPU map has an empty (possibly null) allocation, and an
    // out-of-range CPU must still report -EINVAL rather than -ENOENT.
    if key.is_null() {
        return fail(-ENOENT as i32);
    }
    if cpu < 0 || (cpu as u32) >= slot_count {
        return fail(-EINVAL as i32);
    }
    if data.is_null() {
        return fail(-ENOENT as i32);
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return fail(-ENOENT as i32);
    }
    match unsafe { percpu_slot(data, stride, slot_count, index, cpu as u32) } {
        Some(p) => p,
        None => fail(-EINVAL as i32),
    }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup_on_cpu(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    if data.is_null() || key.is_null() || cpu >= ncpu {
        return core::ptr::null_mut();
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return core::ptr::null_mut();
    }
    unsafe { percpu_slot(data, stride, slot_count, index, cpu) }
        .unwrap_or(core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    value_size: usize,
    flags: u64,
    cpu: i32,
) -> i64 {
    if !update_flags_valid(flags) {
        return -EINVAL;
    }
    if key.is_null() {
        return -ENOENT;
    }
    // Reject an out-of-range CPU before computing any slot offset, so a
    // zero-CPU map cannot be written out of bounds.
    if cpu < 0 || (cpu as u32) >= slot_count {
        return -EINVAL;
    }
    if data.is_null() || value.is_null() {
        return -EINVAL;
    }
    let index = unsafe { read_key(key) };
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return -EEXIST;
    }
    if index >= max_entries {
        return -E2BIG;
    }
    let slot = match unsafe {
        percpu_slot(data, stride, slot_count, index, cpu as u32)
    } {
        Some(p) => p,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, value_size) };
    0
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup_userspace(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
) -> *mut u8 {
    if data.is_null() || key.is_null() {
        return core::ptr::null_mut();
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return core::ptr::null_mut();
    }
    unsafe { percpu_slot(data, stride, slot_count, index, 0) }
        .unwrap_or(core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update_userspace(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    ncpu: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if data.is_null() || value.is_null() || key.is_null() {
        return -EINVAL;
    }
    if !update_flags_valid(flags) {
        return -EINVAL;
    }
    let index = unsafe { read_key(key) };
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return -EEXIST;
    }
    if index >= max_entries {
        return -E2BIG;
    }
    let slot = match unsafe { percpu_slot(data, stride, slot_count, index, 0) } {
        Some(p) => p,
        None => return -E2BIG,
    };
    let copy_len = match checked_mul_add(ncpu as usize, stride, 0) {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, copy_len) };
    0
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_next_key(
    max_entries: u32,
    key: *const u8,
    next_key: *mut u8,
) -> i32 {
    unsafe { dense_next_key(max_entries, key, next_key) }
}

// ---------------------------------------------------------------------------
// Dense four-byte signed slot arrays: PROG_ARRAY (invalid = -1),
// PERF_EVENT_ARRAY (invalid = -1) and ARRAY_OF_MAPS (empty = 0).
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_required_bytes(max_entries: u32) -> u64 {
    match checked_mul_add(max_entries as usize, 4, 0) {
        Some(size) => size as u64,
        None => INVALID_SIZE,
    }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_fill(
    data: *mut u8,
    max_entries: u32,
    pattern: i32,
) {
    if data.is_null() {
        return;
    }
    for index in 0..max_entries {
        let offset = match checked_mul_add(index as usize, 4, 0) {
            Some(v) => v,
            None => return,
        };
        unsafe {
            (*data.add(offset).cast::<AtomicI32>()).store(pattern, Ordering::Relaxed)
        };
    }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_slot(
    data: *mut u8,
    max_entries: u32,
    index: i64,
) -> *mut i32 {
    if data.is_null() || index < 0 || (index as u32) >= max_entries {
        return core::ptr::null_mut();
    }
    let offset = match checked_mul_add(index as usize, 4, 0) {
        Some(v) => v,
        None => return core::ptr::null_mut(),
    };
    unsafe { data.add(offset).cast::<i32>() }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_load_relaxed(slot: *const i32) -> i32 {
    if slot.is_null() {
        return 0;
    }
    unsafe { (*slot.cast::<AtomicI32>()).load(Ordering::Relaxed) }
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    if slot.is_null() {
        return;
    }
    unsafe { (*slot.cast::<AtomicI32>()).store(value, Ordering::Release) };
}

#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_next_key(
    max_entries: u32,
    key: *const u8,
    next_key: *mut u8,
) -> i32 {
    unsafe { dense_next_key(max_entries, key, next_key) }
}
