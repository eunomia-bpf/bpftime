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
use core::ptr::{copy_nonoverlapping, null_mut};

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
unsafe fn dense_index(
    data: *const u8,
    key: *const u8,
    max_entries: u32,
    flags: u64,
) -> Result<u32, i64> {
    if data.is_null() || key.is_null() || !update_flags_valid(flags) {
        return Err(-EINVAL);
    }
    let index = read_key(key);
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return Err(-EEXIST);
    }
    if index >= max_entries {
        Err(-E2BIG)
    } else {
        Ok(index)
    }
}
#[forbid(unsafe_code)]
fn percpu_slot(
    data: *mut u8,
    stride: usize,
    slot_count: u32,
    index: u32,
    cpu: u32,
) -> Option<*mut u8> {
    let linear = (index as usize)
        .checked_mul(slot_count as usize)?
        .checked_add(cpu as usize)?;
    Some(data.wrapping_add(linear.checked_mul(stride)?))
}

pub(crate) unsafe fn lookup(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
) -> *mut u8 {
    if data.is_null() {
        return null_mut();
    }
    let index = read_key(key);
    if index >= max_entries {
        return null_mut();
    }
    (index as usize)
        .checked_mul(value_size)
        .map_or(null_mut(), |off| data.wrapping_add(off))
}
pub(crate) unsafe fn update(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if value.is_null() {
        return -EINVAL;
    }
    let index = match dense_index(data, key, max_entries, flags) {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let offset = match (index as usize).checked_mul(value_size) {
        Some(v) => v,
        None => return -E2BIG,
    };
    copy_nonoverlapping(value, data.add(offset), value_size);
    0
}
pub(crate) unsafe fn percpu_lookup(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    err_out: *mut i32,
) -> *mut u8 {
    if key.is_null() {
        return fail(err_out, -ENOENT);
    }
    if cpu < 0 || cpu as u32 >= slot_count {
        return fail(err_out, -EINVAL);
    }
    let index = read_key(key);
    if data.is_null() || index >= max_entries {
        return fail(err_out, -ENOENT);
    }
    percpu_slot(data, stride, slot_count, index, cpu as u32)
        .unwrap_or_else(|| fail(err_out, -EINVAL))
}
pub(crate) unsafe fn percpu_lookup_bounded(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    cpu_limit: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    if data.is_null() || key.is_null() || cpu >= cpu_limit {
        return null_mut();
    }
    let index = read_key(key);
    if index >= max_entries {
        return null_mut();
    }
    percpu_slot(data, stride, slot_count, index, cpu).unwrap_or(null_mut())
}
pub(crate) unsafe fn percpu_update(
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
    if value.is_null() {
        return -EINVAL;
    }
    let index = match dense_index(data, key, max_entries, flags) {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let slot = match percpu_slot(data, stride, slot_count, index, cpu as u32) {
        Some(p) => p,
        None => return -E2BIG,
    };
    copy_nonoverlapping(value, slot, value_size);
    0
}
pub(crate) unsafe fn percpu_update_userspace(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    ncpu: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if value.is_null() {
        return -EINVAL;
    }
    let index = match dense_index(data, key, max_entries, flags) {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let slot = match percpu_slot(data, stride, slot_count, index, 0) {
        Some(p) => p,
        None => return -E2BIG,
    };
    // A userspace write replaces every possible-CPU slice of the element.
    let copy_len = match (ncpu as usize).checked_mul(stride) {
        Some(v) => v,
        None => return -E2BIG,
    };
    copy_nonoverlapping(value, slot, copy_len);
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
pub(crate) unsafe fn elem_lookup(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    fd_scratch: *mut i32,
    err_out: *mut i32,
    is_prog_fd: ProgFdValidate,
    syscall: Option<BpfSyscall>,
) -> *mut u8 {
    if kind == 0 {
        return lookup(data, value_size as usize, max_entries, key);
    } // PLAIN: common fast path
    if kind == 1 {
        return percpu_lookup(
            data,
            stride(value_size),
            max_entries,
            slot_count,
            key,
            cpu,
            err_out,
        );
    }
    // Map-of-maps uses unsigned keys and leaves err_out untouched on failure.
    if kind == 4 {
        let index = read_key(key);
        let slot = i32_slot(data, max_entries, index as i64);
        return if slot.is_null() {
            null_mut()
        } else {
            (slot.read_unaligned() as isize as usize) as *mut u8
        };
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
pub(crate) unsafe fn elem_lookup_userspace(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
) -> *mut u8 {
    let index = read_key(key);
    if index >= max_entries {
        return null_mut();
    }
    if kind == 4 {
        // Inner map fds never resolve to 0/1/2, so 0 means empty.
        let slot = i32_slot(data, max_entries, index as i64);
        return if slot.is_null() || slot.read_unaligned() == 0 {
            null_mut()
        } else {
            slot as *mut u8
        };
    }
    if kind != 1 {
        return lookup(data, value_size as usize, max_entries, key);
    }
    percpu_lookup_bounded(
        data,
        stride(value_size),
        max_entries,
        slot_count,
        slot_count,
        key,
        0,
    )
}
pub(crate) unsafe fn elem_update(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
    cpu: i32,
    is_prog_fd: ProgFdValidate,
    notify: ProgArrayNotify,
    syscall: Option<BpfSyscall>,
) -> i64 {
    if kind == 2 || kind == 3 {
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
        return 0;
    }
    if kind == 1 {
        return percpu_update(
            data,
            stride(value_size),
            max_entries,
            slot_count,
            key,
            value,
            value_size as usize,
            flags,
            cpu,
        );
    }
    // PLAIN / MAP_OF_MAPS dense byte array. Kernel map-in-map accepts BPF_ANY
    // only, so a non-zero flag is rejected before the copy for kind 4.
    if kind == 4 && flags != 0 {
        return -EINVAL;
    }
    update(data, value_size as usize, max_entries, key, value, flags)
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
