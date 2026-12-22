/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! All five fixed-slot userspace array map kinds over one flat preallocated
//! shared-memory byte slice: dense byte arrays (`ARRAY`, `ARRAY_OF_MAPS`), an
//! 8-byte-strided `PERCPU_ARRAY`, and four-byte slot arrays (`PROG_ARRAY`,
//! `PERF_EVENT_ARRAY`; invalid `-1`, empty `0`). Bounds are checked explicitly,
//! nothing panics.
use crate::ffi::bump_generation;
use crate::sys::{fail, prog_fd, prog_id, read_key, store_i32, E2BIG, EEXIST, EINVAL, ENOENT};
use core::ptr::null_mut;
const BPF_NOEXIST: u32 = 1;
const BPF_EXIST: u32 = 2;
const INVALID_ENTRY: i32 = -1;
// Userspace prog fds are encoded as negative values below INVALID_ENTRY (-1).
#[forbid(unsafe_code)]
const fn prog_entry(fd: i32) -> i32 {
    (-2i32).wrapping_sub(fd)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
#[forbid(unsafe_code)]
pub fn stride(value_size: u32) -> usize {
    (value_size as usize + 7) & !7
}
// Ordinary arrays are the single-slot case of the same checked geometry.
#[forbid(unsafe_code)]
pub(crate) fn lookup(
    data: *mut u8,
    (stride, n, slots): (usize, u32, u32),
    key: Option<u32>,
    cpu: i32,
) -> Result<*mut u8, i64> {
    let index = key.ok_or(-ENOENT)?;
    return_if!(stride == 0 || cpu as u32 >= slots, Err(-EINVAL));
    return_if!(data.is_null() || index >= n, Err(-ENOENT));
    let pos = (index as usize)
        .checked_mul(slots as usize)
        .and_then(|i| i.checked_add(cpu as usize))
        .and_then(|i| i.checked_mul(stride))
        .ok_or(-EINVAL)?;
    Ok(data.wrapping_add(pos))
}
#[forbid(unsafe_code)]
pub(crate) fn update(
    data: *mut u8,
    (stride, n, slots): (usize, u32, u32),
    key: Option<u32>,
    cpu: Option<i32>,
    flags: u64,
    copy: impl FnOnce(*mut u8),
) -> i64 {
    // High bits carry private bpftime operations.
    let flags = flags as u32;
    return_if!(flags > BPF_EXIST, -EINVAL);
    let i = some_or_return!(key, if cpu.is_some() { -ENOENT } else { -EINVAL });
    let c = cpu.unwrap_or(0);
    return_if!(
        stride == 0 || n == 0 || data.is_null() || c as u32 >= slots,
        -EINVAL
    );
    return_if!(i >= n, -E2BIG);
    return_if!(flags == BPF_NOEXIST, -EEXIST);
    let Ok(dst) = lookup(data, (stride, n, slots), key, c) else {
        return -E2BIG;
    };
    copy(dst);
    0
}
#[forbid(unsafe_code)]
fn i32_slot(data: *mut u8, n: u32, index: i64) -> *mut i32 {
    lookup(data, (4, n, 1), u32::try_from(index).ok(), 0)
        .unwrap_or(null_mut())
        .cast()
}
pub(crate) unsafe fn next_key(max_entries: u32, key: *const u8, next_key: *mut u8) -> i64 {
    return_if!(next_key.is_null(), -EINVAL);
    // Out-of-range restarts at 0; only the last index reports -ENOENT; empty
    // slots are still visited.
    let index = read_key(key);
    let next = if index >= max_entries {
        0
    } else {
        return_if!(index + 1 == max_entries, -ENOENT);
        index + 1
    };
    next_key.cast::<u32>().write_unaligned(next);
    0
}
pub(crate) unsafe fn fd_lookup(
    data: *mut u8,
    kind: u32,
    max_entries: u32,
    key: *const u8,
    fd_scratch: *mut i32,
    err_out: *mut i32,
) -> *mut u8 {
    // Map-of-maps uses unsigned keys and leaves err_out untouched on failure.
    if kind == 4 {
        let slot = i32_slot(data, max_entries, read_key(key) as i64);
        return_if!(slot.is_null(), null_mut());
        let v = if slot.is_aligned() {
            crate::sys::load32(slot.cast()) as i32
        } else {
            slot.read_unaligned()
        };
        if !fd_scratch.is_null() {
            return_if!(v == 0, null_mut());
            fd_scratch.write_unaligned(v);
            return fd_scratch.cast();
        }
        return (v as isize as usize) as *mut u8;
    }
    // Four-byte fd/id slots: PERF_EVENT (2), PROG_ARRAY (3), MAP_OF_MAPS (4).
    let slot = i32_slot(data, max_entries, read_key(key) as i32 as i64);
    return_if!(slot.is_null(), fail(err_out, -EINVAL));
    return_if!(kind == 2, slot as *mut u8);
    return_if!(kind != 3, null_mut());
    return_if!(fd_scratch.is_null(), fail(err_out, -EINVAL));
    let fd = match slot.read_unaligned() {
        INVALID_ENTRY => return fail(err_out, -ENOENT),
        id if id >= 0 => prog_fd(id as u32) as i32,
        entry => {
            let fd = prog_entry(entry);
            return_if!(
                crate::ffi::bpftime_is_prog_fd(fd) == 0,
                fail(err_out, -ENOENT)
            );
            fd
        }
    };
    return_if!(fd < 0, fail(err_out, -ENOENT));
    // Return the caller's stable per-thread slot, not shared memory.
    fd_scratch.write_unaligned(fd);
    fd_scratch.cast()
}
pub(crate) unsafe fn fd_update(
    data: *mut u8,
    kind: u32,
    max_entries: u32,
    key: *const u8,
    value: *const u8,
) -> i64 {
    let slot = i32_slot(data, max_entries, read_key(key) as i32 as i64);
    return_if!(slot.is_null() || value.is_null(), -EINVAL);
    let v = value.cast::<i32>().read_unaligned();
    if kind == 2 {
        store_i32(slot, v);
        return 0;
    }
    let entry = if crate::ffi::bpftime_is_prog_fd(v) != 0 {
        prog_entry(v)
    } else {
        match prog_id(v) {
            Ok(id) => id,
            Err(err) => return err,
        }
    };
    store_i32(slot, entry);
    bump_generation();
    0
}
pub(crate) unsafe fn delete(data: *mut u8, kind: u32, max_entries: u32, key: *const u8) -> i64 {
    // Kernel tests say an element in an array map can't be deleted.
    let slot = i32_slot(data, max_entries, read_key(key) as i32 as i64);
    return_if!(slot.is_null() || !matches!(kind, 2 | 3), -EINVAL);
    store_i32(slot, INVALID_ENTRY);
    if kind == 3 {
        bump_generation();
    }
    0
}
