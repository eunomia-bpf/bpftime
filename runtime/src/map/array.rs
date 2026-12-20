/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! All five fixed-slot userspace array map kinds over one flat preallocated
//! shared-memory byte slice: dense byte arrays (`ARRAY`, `ARRAY_OF_MAPS`), an
//! 8-byte-strided `PERCPU_ARRAY`, and four-byte slot arrays (`PROG_ARRAY`,
//! `PERF_EVENT_ARRAY`; invalid `-1`, empty `0`). Bounds are checked explicitly,
//! nothing panics; host services arrive as callbacks from the caller.

use crate::sys::{
    fail, prog_fd, prog_id, read_key, store_i32, BpfSyscall, E2BIG, EEXIST, EINVAL, ENOENT,
};
use core::ptr::null_mut;

const BPF_ANY: u64 = 0; // kernel update flags; only the low 32 bits are valid
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;
const INVALID_ENTRY: i32 = -1;
// Host services are per-call callbacks, never stored in shared memory.
pub(crate) type ProgFdValidate = Option<unsafe extern "C" fn(i32) -> i32>;
pub(crate) type ProgArrayNotify = Option<unsafe extern "C" fn()>;

/// Kernel `check_update_flags`: high bits carry private bpftime operations.
#[forbid(unsafe_code)]
fn update_flags_valid(flags: u64) -> bool {
    matches!(flags & 0xFFFF_FFFF, BPF_ANY | BPF_NOEXIST | BPF_EXIST)
}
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
    if cpu as u32 >= slots {
        return Err(-EINVAL);
    }
    if data.is_null() || index >= n {
        return Err(-ENOENT);
    }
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
    if !update_flags_valid(flags) {
        return -EINVAL;
    }
    let Some(i) = key else {
        return if cpu.is_some() { -ENOENT } else { -EINVAL };
    };
    let c = cpu.unwrap_or(0) as u32;
    if data.is_null() || c >= slots {
        return -EINVAL;
    }
    if i >= n {
        return -E2BIG;
    }
    if flags as u32 == BPF_NOEXIST as u32 {
        return -EEXIST;
    }
    let Ok(dst) = lookup(data, (stride, n, slots), key, c as i32) else {
        return -E2BIG;
    };
    copy(dst);
    0
}
#[forbid(unsafe_code)]
pub(crate) fn i32_slot(data: *mut u8, max_entries: u32, index: i64) -> *mut i32 {
    if data.is_null() || !(0..max_entries as i64).contains(&index) {
        return null_mut();
    }
    let offset = match (index as usize).checked_mul(4) {
        Some(v) => v,
        None => return null_mut(),
    };
    data.wrapping_add(offset).cast()
}
pub(crate) unsafe fn next_key(max_entries: u32, key: *const u8, next_key: *mut u8) -> i64 {
    if next_key.is_null() {
        return -EINVAL;
    }
    // Out-of-range restarts at 0; only the last index reports -ENOENT; empty
    // slots are still visited.
    let index = read_key(key);
    let out = next_key.cast::<u32>();
    if index >= max_entries {
        out.write_unaligned(0);
        return 0;
    }
    if index == max_entries - 1 {
        return -ENOENT;
    }
    out.write_unaligned(index + 1);
    0
}
pub(crate) unsafe fn fd_lookup(
    data: *mut u8,
    kind: u32,
    max_entries: u32,
    key: *const u8,
    fd_scratch: *mut i32,
    err_out: *mut i32,
    (is_prog_fd, syscall): (ProgFdValidate, Option<BpfSyscall>),
) -> *mut u8 {
    // Map-of-maps uses unsigned keys and leaves err_out untouched on failure.
    if kind == 4 {
        let slot = i32_slot(data, max_entries, read_key(key) as i64);
        if slot.is_null() {
            return null_mut();
        }
        let v = if slot.is_aligned() {
            crate::sys::load32(slot.cast()) as i32
        } else {
            slot.read_unaligned()
        };
        if !fd_scratch.is_null() {
            if v == 0 {
                return null_mut();
            }
            fd_scratch.write_unaligned(v);
            return fd_scratch.cast();
        }
        return (v as isize as usize) as *mut u8;
    }
    // Four-byte fd/id slots: PERF_EVENT (2), PROG_ARRAY (3), MAP_OF_MAPS (4).
    let slot = i32_slot(data, max_entries, read_key(key) as i32 as i64);
    if slot.is_null() {
        return fail(err_out, -EINVAL);
    }
    if kind == 2 {
        return slot as *mut u8;
    }
    if kind != 3 {
        return null_mut();
    }
    if fd_scratch.is_null() {
        return fail(err_out, -EINVAL);
    }
    let fd = match slot.read_unaligned() {
        INVALID_ENTRY => return fail(err_out, -ENOENT),
        id if id >= 0 => prog_fd(id as u32, syscall) as i32,
        entry => {
            let fd = prog_entry(entry);
            if !is_prog_fd.is_some_and(|check| check(fd) != 0) {
                return fail(err_out, -ENOENT);
            }
            fd
        }
    };
    if fd < 0 {
        return fail(err_out, -ENOENT);
    }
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
    (is_prog_fd, notify, syscall): (ProgFdValidate, ProgArrayNotify, Option<BpfSyscall>),
) -> i64 {
    let k = read_key(key) as i32;
    let slot = i32_slot(data, max_entries, k as i64);
    if slot.is_null() || value.is_null() {
        return -EINVAL;
    }
    let v = value.cast::<i32>().read_unaligned();
    if kind == 2 {
        store_i32(slot, v);
        return 0;
    }
    let (Some(check), Some(notify)) = (is_prog_fd, notify) else {
        return -EINVAL;
    };
    let entry = if check(v) != 0 {
        prog_entry(v)
    } else {
        match prog_id(v, syscall) {
            Ok(id) => id,
            Err(err) => return err,
        }
    };
    store_i32(slot, entry);
    notify();
    0
}
pub(crate) unsafe fn delete(
    data: *mut u8,
    kind: u32,
    max_entries: u32,
    key: *const u8,
    notify: ProgArrayNotify,
) -> i64 {
    // Kernel tests say an element in an array map can't be deleted.
    let slot = i32_slot(data, max_entries, read_key(key) as i32 as i64);
    if slot.is_null() || !matches!(kind, 2 | 3) || (kind == 3 && notify.is_none()) {
        return -EINVAL;
    }
    store_i32(slot, INVALID_ENTRY);
    if let (3, Some(notify)) = (kind, notify) {
        notify();
    }
    0
}
