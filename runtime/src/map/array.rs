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
use crate::sys::{
    atomic_load_bytes, atomic_store_bytes, fail, load32, prog_fd, prog_id, read_key, store_i32,
    task::scratch, E2BIG, EEXIST, EINVAL, ENOENT,
};
use crate::{bump_generation, my_sched_getcpu, MapPlan};
use core::ptr::null_mut;
const BPF_NOEXIST: u32 = 1;
const BPF_EXIST: u32 = 2;
const INVALID_ENTRY: i32 = -1;
// Userspace prog fds are encoded as negative values below INVALID_ENTRY (-1).
const fn prog_entry(fd: i32) -> i32 {
    (-2i32).wrapping_sub(fd)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
pub fn stride(value_size: u32) -> usize {
    (value_size as usize + 7) & !7
}
impl MapPlan {
    #[inline(always)]
    fn slot(&self, data: Data, key: u32, cpu: u32) -> Result<Data, i64> {
        return_if!(self.size == 0, Err(-EINVAL));
        return_if!(self.array_kind == 1 && cpu >= self.slots, Err(-EINVAL));
        return_if!(data.is_null() || key >= self.entries, Err(-ENOENT));
        let pos = if self.array_kind == 1 {
            let i = key as usize * self.slots as usize + cpu as usize;
            i.checked_mul(stride(self.size)).ok_or(-EINVAL)?
        } else {
            key as usize * self.size as usize
        };
        Ok(data.wrapping_add(pos))
    }
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn array_lookup(&self, data: Data, k: Key, cpu: i32, err: &mut i32) -> Data {
        let read = |p: Key| {
            let mut n = u32::MAX;
            if !p.is_null() {
                unsafe { atomic_load_bytes(p, (&raw mut n).cast(), 4) };
            }
            n
        };
        let key = read(k);
        let kind = self.array_kind;
        return_if!(kind == 0, self.slot(data, key, 0).unwrap_or(null_mut()));
        let mut ignored = 0;
        if kind == 1 {
            let (cpu, err) = match cpu {
                -1 => (0, &mut ignored),
                i32::MIN => (my_sched_getcpu(), err),
                _ => (cpu, err),
            };
            return_if!(k.is_null(), fail(err, -ENOENT));
            return self
                .slot(data, key, cpu as u32)
                .unwrap_or_else(|rc| fail(err, rc));
        }
        // Map-of-maps uses unsigned keys and leaves err untouched on failure.
        let err = if kind == 4 { &mut ignored } else { err };
        let slot = some_or_return!(self.fd_slot(data, key), fail(err, -EINVAL));
        return_if!(kind == 2, slot.cast());
        let entry = if slot.is_aligned() {
            unsafe { load32(slot.cast()) }
        } else {
            read(slot.cast())
        } as i32;
        let fd = match entry {
            id if kind == 4 => {
                return_if!(cpu != -1 || id == 0, id as isize as Data);
                id
            }
            INVALID_ENTRY => return fail(err, -ENOENT),
            id if id >= 0 => prog_fd(id as u32) as i32,
            entry => {
                let fd = prog_entry(entry);
                return_if!(!crate::is_program(fd), fail(err, -ENOENT));
                fd
            }
        };
        return_if!(kind == 3 && fd < 0, fail(err, -ENOENT));
        let dst = scratch();
        return_if!(dst.is_null(), fail(err, -crate::sys::ENOSPC));
        unsafe { dst.write_unaligned(fd) };
        dst.cast()
    }
    fn fd_slot(&self, data: Data, key: u32) -> Option<*mut i32> {
        return_if!(self.array_kind != 4 && key > i32::MAX as u32, None);
        Some(self.slot(data, key, 0).ok()?.cast())
    }
    // A syscall includes padding. Keep its atomic widths identical to a
    // helper accessing just the value in one CPU slot.
    pub(crate) fn cpu_parts(&self, mut copy: impl FnMut(usize, usize)) {
        let size = self.size as usize;
        let width = stride(self.size);
        return_if!(width == size, copy(0, width * self.ncpu as usize));
        for i in 0..self.ncpu as usize {
            copy(i * width, size);
            copy(i * width + size, width - size);
        }
    }
    #[allow(unsafe_code)]
    pub(crate) unsafe fn array_update(&self, d: Data, k: Key, v: Key, f: u64, sys: bool) -> i64 {
        let kind = self.array_kind;
        return_if!(matches!(kind, 2 | 3), unsafe {
            self.fd_store(d, k, Some(v))
        });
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
        return_if!(self.entries == 0 || d.is_null() || v.is_null(), -EINVAL);
        let dst = match self.slot(d, unsafe { read_key(k) }, cpu as u32) {
            Ok(slot) => slot,
            Err(rc) if rc == -ENOENT => return -E2BIG,
            Err(rc) => return rc,
        };
        return_if!(flags == BPF_NOEXIST, -EEXIST);
        let store = |off, n| unsafe { atomic_store_bytes(dst.add(off), v.add(off), n) };
        match self.size {
            _ if all => self.cpu_parts(store),
            8 => store(0, 8),
            4 => store(0, 4),
            n => store(0, n as usize),
        }
        0
    }
}
#[allow(unsafe_code)]
pub(crate) unsafe fn next_key(max_entries: u32, key: Key, next_key: Data) -> i64 {
    return_if!(next_key.is_null(), -EINVAL);
    // Out-of-range restarts at 0; only the last index reports -ENOENT; empty
    // slots are still visited.
    let index = unsafe { read_key(key) };
    let next = if index >= max_entries { 0 } else { index + 1 };
    return_if!(next != 0 && next == max_entries, -ENOENT);
    unsafe { next_key.cast::<u32>().write_unaligned(next) };
    0
}
impl MapPlan {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn fd_store(&self, d: Data, k: Key, value: Option<Key>) -> i64 {
        let kind = self.array_kind;
        return_if!(!matches!(kind, 2 | 3), -EINVAL);
        let slot = some_or_return!(self.fd_slot(d, unsafe { read_key(k) }), -EINVAL);
        let entry = if let Some(value) = value {
            return_if!(value.is_null(), -EINVAL);
            let v = unsafe { read_key(value) } as i32;
            match kind {
                2 => v,
                _ if crate::is_program(v) => prog_entry(v),
                _ => status!(prog_id(v)),
            }
        } else {
            INVALID_ENTRY
        };
        unsafe { store_i32(slot, entry) };
        if kind == 3 {
            bump_generation();
        }
        0
    }
}
