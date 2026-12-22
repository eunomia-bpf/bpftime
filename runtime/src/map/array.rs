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
use super::{Data, Key};
use crate::ffi::{bump_generation, my_sched_getcpu, scratch, MapPlan};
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
fn lookup(
    data: Data,
    (stride, n, slots): (usize, u32, u32),
    key: Option<u32>,
    cpu: i32,
) -> Result<Data, i64> {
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
impl MapPlan {
    fn shape(&self) -> (usize, u32, u32) {
        match self.array_kind {
            1 => (stride(self.size), self.entries, self.slots),
            _ => (self.size as usize, self.entries, 1),
        }
    }
    pub(crate) unsafe fn array_lookup(&self, data: Data, k: Key, cpu: i32, err: *mut i32) -> Data {
        let key = read_key(k);
        match self.array_kind {
            0 => lookup(data, self.shape(), Some(key), 0).unwrap_or(null_mut()),
            1 => {
                let (cpu, err) = match cpu {
                    -1 => (0, null_mut()),
                    i32::MIN => (my_sched_getcpu(), err),
                    _ => (cpu, err),
                };
                let i = (!k.is_null()).then_some(key);
                lookup(data, self.shape(), i, cpu).unwrap_or_else(|rc| fail(err, rc))
            }
            _ => self.fd_lookup(data, key, cpu == -1, err),
        }
    }
    pub(crate) unsafe fn array_update(&self, d: Data, k: Key, v: Key, f: u64, sys: bool) -> i64 {
        let kind = self.array_kind;
        return_if!(matches!(kind, 2 | 3), self.fd_store(d, k, Some(v)));
        return_if!(kind == 4 && (!sys || f != 0), -EINVAL);
        let per_cpu = kind == 1;
        let all = per_cpu && sys;
        return_if!(all && (k.is_null() || self.ncpu > self.slots), -EINVAL);
        let cpu = if per_cpu && !sys {
            my_sched_getcpu()
        } else {
            0
        };
        let flags = f as u32;
        return_if!(flags > BPF_EXIST, -EINVAL);
        return_if!(k.is_null(), if per_cpu { -ENOENT } else { -EINVAL });
        let shape @ (width, n, slots) = self.shape();
        return_if!(width == 0 || n == 0 || cpu as u32 >= slots, -EINVAL);
        return_if!(d.is_null() || v.is_null(), -EINVAL);
        let i = read_key(k);
        return_if!(i >= n, -E2BIG);
        return_if!(flags == BPF_NOEXIST, -EEXIST);
        let dst = some_or_return!(lookup(d, shape, Some(i), cpu).ok(), -E2BIG);
        // Only real CPU slots are visible to syscalls.
        let bytes = if all {
            width * self.ncpu as usize
        } else {
            self.size as usize
        };
        match bytes {
            8 => v.copy_to_nonoverlapping(dst, 8),
            4 => v.copy_to_nonoverlapping(dst, 4),
            _ => v.copy_to_nonoverlapping(dst, bytes),
        }
        0
    }
}
#[forbid(unsafe_code)]
fn i32_slot(data: Data, n: u32, index: i64) -> *mut i32 {
    lookup(data, (4, n, 1), u32::try_from(index).ok(), 0)
        .unwrap_or(null_mut())
        .cast()
}
pub(crate) unsafe fn next_key(max_entries: u32, key: Key, next_key: Data) -> i64 {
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
impl MapPlan {
    unsafe fn fd_lookup(&self, data: Data, key: u32, sys: bool, err_out: *mut i32) -> Data {
        let (kind, max_entries) = (self.array_kind, self.entries);
        // Map-of-maps uses unsigned keys and leaves err_out untouched on failure.
        if kind == 4 {
            let slot = i32_slot(data, max_entries, key as i64);
            return_if!(slot.is_null(), null_mut());
            let v = if slot.is_aligned() {
                crate::sys::load32(slot.cast()) as i32
            } else {
                slot.read_unaligned()
            };
            return_if!(!sys || v == 0, v as isize as *mut u8);
            let dst = scratch();
            dst.write_unaligned(v);
            return dst.cast();
        }
        // Four-byte fd/id slots: PERF_EVENT (2), PROG_ARRAY (3), MAP_OF_MAPS (4).
        let slot = i32_slot(data, max_entries, key as i32 as i64);
        return_if!(slot.is_null(), fail(err_out, -EINVAL));
        return_if!(kind == 2, slot as *mut u8);
        return_if!(kind != 3, null_mut());
        let fd_scratch = scratch();
        let fd = match slot.read_unaligned() {
            INVALID_ENTRY => return fail(err_out, -ENOENT),
            id if id >= 0 => prog_fd(id as u32) as i32,
            entry => {
                let fd = prog_entry(entry);
                return_if!(!crate::ffi::is_program(fd), fail(err_out, -ENOENT));
                fd
            }
        };
        return_if!(fd < 0, fail(err_out, -ENOENT));
        // Return the caller's stable per-thread slot, not shared memory.
        fd_scratch.write_unaligned(fd);
        fd_scratch.cast()
    }
    pub(crate) unsafe fn fd_store(&self, d: Data, k: Key, value: Option<Key>) -> i64 {
        let kind = self.array_kind;
        let slot = i32_slot(d, self.entries, read_key(k) as i32 as i64);
        return_if!(slot.is_null() || !matches!(kind, 2 | 3), -EINVAL);
        let entry = if let Some(value) = value {
            return_if!(value.is_null(), -EINVAL);
            let v = value.cast::<i32>().read_unaligned();
            match kind {
                2 => v,
                _ if crate::ffi::is_program(v) => prog_entry(v),
                _ => status!(prog_id(v)),
            }
        } else {
            INVALID_ENTRY
        };
        store_i32(slot, entry);
        if kind == 3 {
            bump_generation();
        }
        0
    }
}
