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
//! Every function takes raw pointers into shared memory, validates every bound
//! explicitly, and never panics. Returned error codes mirror the Linux UAPI
//! values on every supported target.

use core::sync::atomic::{AtomicI32, Ordering};

// Linux UAPI errno values returned to BPF programs and the syscall layer.
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const E2BIG: i64 = 7;
// Kernel update flags; only the low 32 bits carry BPF_ANY/NOEXIST/EXIST.
const BPF_ANY: u64 = 0;
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;

/// Compute `a * b + c` with checked arithmetic; `None` means the result does
/// not fit in `usize` (shared-memory offset calculations feed this directly).
fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}

/// Read a four-byte array key. A null key yields `u32::MAX`, which is out of
/// range for every real map and therefore restarts key iteration at zero.
unsafe fn read_key(key: *const u8) -> u32 {
    if key.is_null() {
        u32::MAX
    } else {
        key.cast::<u32>().read_unaligned()
    }
}

/// Kernel `check_update_flags` semantics: the high bits carry private bpftime
/// operations, so only the low 32 bits are validated.
fn update_flags_valid(flags: u64) -> bool {
    matches!(flags & 0xFFFF_FFFF, BPF_ANY | BPF_NOEXIST | BPF_EXIST)
}

/// Validate a dense-array update and return the in-range key, or a negative
/// errno. Shared by the byte-array and per-CPU userspace update paths.
unsafe fn checked_array_index(
    data: *const u8,
    value: *const u8,
    key: *const u8,
    max_entries: u32,
    flags: u64,
) -> Result<u32, i64> {
    if data.is_null() || value.is_null() || key.is_null() {
        return Err(-EINVAL);
    }
    if !update_flags_valid(flags) {
        return Err(-EINVAL);
    }
    let index = read_key(key);
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return Err(-EEXIST);
    }
    if index >= max_entries {
        return Err(-E2BIG);
    }
    Ok(index)
}

/// Byte offset of element `index`, or `None` on overflow.
unsafe fn element_offset(index: u32, value_size: usize) -> Option<usize> {
    checked_mul_add(index as usize, value_size, 0)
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
    let index = match unsafe { checked_array_index(data, value, key, max_entries, flags) } {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let offset = match unsafe { element_offset(index, value_size) } {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, data.add(offset), value_size) };
    0
}

/// Per-CPU slot byte offset `(index * slot_count + cpu) * stride`, or `None`
/// when the geometry overflows `usize`. The 8-byte stride matches the layout
/// the bpf syscall uses for per-CPU values.
unsafe fn percpu_slot(
    data: *mut u8,
    stride: usize,
    slot_count: u32,
    index: u32,
    cpu: u32,
) -> Option<*mut u8> {
    let linear = checked_mul_add(index as usize, slot_count as usize, cpu as usize)?;
    Some(unsafe { data.add(checked_mul_add(linear, stride, 0)?) })
}

/// Resolve a validated key to its per-CPU slot, or `None` out of range. The
/// caller guarantees `data` and `key` are non-null.
unsafe fn percpu_elem(
    data: *mut u8,
    stride: usize,
    slot_count: u32,
    max_entries: u32,
    key: *const u8,
    cpu: u32,
) -> Option<*mut u8> {
    let index = read_key(key);
    if index >= max_entries {
        return None;
    }
    percpu_slot(data, stride, slot_count, index, cpu)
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
    // Record the negative code when the caller asked for one, then return a
    // null element.
    let fail = |code: i32| {
        if !err_out.is_null() {
            unsafe { err_out.write(code) };
        }
        core::ptr::null_mut()
    };
    // Validate the key and CPU before touching the backing slice: a zero-CPU
    // map has an empty (possibly null) allocation, and an out-of-range CPU
    // must report -EINVAL rather than -ENOENT.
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

/// Bounded per-CPU lookup shared by the explicit-CPU and userspace paths. The
/// constructor provisions slot_count >= ncpu >= 1, so the explicit-CPU caller
/// bounds by ncpu while the userspace caller passes cpu = 0 and the slot
/// count; both reject a null data/key and return NULL past the CPU limit.
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup_bounded(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    cpu_limit: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    if data.is_null() || key.is_null() || cpu >= cpu_limit {
        return core::ptr::null_mut();
    }
    unsafe { percpu_elem(data, stride, slot_count, max_entries, key, cpu) }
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
    // Reject an out-of-range CPU before computing any offset, so a zero-CPU
    // map cannot be written out of bounds.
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
    let slot = match unsafe { percpu_slot(data, stride, slot_count, index, cpu as u32) } {
        Some(p) => p,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, value_size) };
    0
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
    let index = match unsafe { checked_array_index(data, value, key, max_entries, flags) } {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let slot = match unsafe { percpu_slot(data, stride, slot_count, index, 0) } {
        Some(p) => p,
        None => return -E2BIG,
    };
    // A userspace write replaces every possible-CPU slice of the element.
    let copy_len = match checked_mul_add(ncpu as usize, stride, 0) {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, copy_len) };
    0
}

/// Bounds-checked pointer to a dense four-byte signed slot, used by
/// PROG_ARRAY (invalid = -1), PERF_EVENT_ARRAY (invalid = -1) and
/// ARRAY_OF_MAPS (empty = 0).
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

/// Release atomic store of a four-byte slot through a raw pointer. The
/// shared-memory word is reached through `AtomicI32` on a raw pointer (never
/// an `&[u8]` reference), so a process mapping the same segment at another
/// address observes the complete value instead of a torn cross-process update.
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    if slot.is_null() {
        return;
    }
    unsafe { (*slot.cast::<AtomicI32>()).store(value, Ordering::Release) };
}
