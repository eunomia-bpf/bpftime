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
#![allow(unsafe_code)]
use super::{dispatch::*, Data, Key};
use crate::sys::{
    atomic_store_bytes, fail, prog_fd, prog_id, read_key, task::scratch, ShmSlice, E2BIG, EEXIST,
    EINVAL, ENOENT,
};
use crate::{bump_generation, MapPlan};
use core::sync::atomic::{Ordering::*, *};
// Userspace program fds are encoded below the empty-entry sentinel (-1).
const fn prog_entry(fd: i32) -> i32 {
    (-2i32).wrapping_sub(fd)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
pub fn stride(value_size: u32) -> usize {
    (value_size as usize + 7) & !7
}
impl MapPlan {
    #[inline(always)]
    fn slot(&self, d: ShmSlice, key: u32, cpu: i32) -> Result<Data, i64> {
        let per_cpu = self.ty == PERCPU_ARRAY;
        let offset = if per_cpu { self.cpu_offset(cpu)? } else { 0 };
        return_if!(self.size == 0, Err(-EINVAL));
        return_if!(key >= self.entries || d.0.is_empty(), Err(-ENOENT));
        let off = key as usize * self.width() + offset;
        let slot = d.range(off, self.size as usize);
        (!slot.0.is_empty()).then(|| slot.ptr()).ok_or(-EINVAL)
    }
    fn fd_slot<'a>(&self, d: ShmSlice<'a>, key: u32) -> Option<&'a AtomicI32> {
        return_if!(self.ty != ARRAY_OF_MAPS && key > i32::MAX as u32, None);
        // The plan reserves aligned, four-byte descriptor entries.
        let slot = self.slot(d, key, 0).ok()?.cast::<i32>();
        slot.is_aligned()
            .then(|| unsafe { AtomicI32::from_ptr(slot) })
    }
    #[inline(always)]
    pub(crate) unsafe fn array_lookup(&self, d: ShmSlice, k: Key, cpu: i32, err: &mut i32) -> Data {
        let key = unsafe { read_key(k) };
        let kind = self.ty;
        let err = match (kind, cpu) {
            (ARRAY | ARRAY_OF_MAPS, _) | (PERCPU_ARRAY, -1) => &mut 0,
            _ => err,
        };
        if kind == ARRAY {
            return_if!(key >= self.entries || self.size == 0, core::ptr::null_mut());
            let off = key as usize * self.size as usize;
            return_if!(
                off.saturating_add(self.size as usize) > d.0.len(),
                core::ptr::null_mut()
            );
            return d.ptr().wrapping_add(off);
        }
        if kind == PERCPU_ARRAY {
            return_if!(k.is_null(), fail(err, -ENOENT));
            return self.slot(d, key, cpu).unwrap_or_else(|rc| fail(err, rc));
        }
        let slot = some_or_return!(self.fd_slot(d, key), fail(err, -EINVAL));
        return_if!(kind == PERF_EVENT_ARRAY, slot.as_ptr().cast());
        let entry = slot.load(Acquire);
        if kind == ARRAY_OF_MAPS {
            return_if!(cpu != -1 || entry == 0, entry as isize as Data);
            return descriptor(entry, err);
        }
        let fd = match entry {
            -1 => -1,
            id if id >= 0 => prog_fd(id as u32) as i32,
            _ => prog_entry(entry),
        };
        let invalid = fd < 0 || entry < -1 && !crate::is_program(fd);
        return_if!(invalid, fail(err, -ENOENT));
        descriptor(fd, err)
    }
    // A syscall includes padding. Keep its atomic widths identical to a
    // helper accessing just the value in one CPU slot.
    pub(crate) fn copy_parts(&self, all: bool, mut copy: impl FnMut(usize, usize)) {
        let size = self.size as usize;
        return_if!(!all, copy(0, size));
        let width = stride(self.size);
        return_if!(width == size, copy(0, width * self.ncpu as usize));
        for i in 0..self.ncpu as usize {
            copy(i * width, size);
            copy(i * width + size, width - size);
        }
    }
    pub(crate) unsafe fn update(&self, d: ShmSlice, k: Key, v: Key, f: u64, sys: bool) -> i64 {
        let kind = self.ty;
        return_if!(kind == ARRAY_OF_MAPS && (!sys || f != 0), -EINVAL);
        let per_cpu = kind == PERCPU_ARRAY;
        let all = per_cpu && sys;
        return_if!(all && (k.is_null() || self.ncpu > self.slots), -EINVAL);
        let cpu = if sys { -1 } else { i32::MIN };
        let flags = f as u32;
        return_if!(flags > 2, -EINVAL);
        return_if!(k.is_null(), if per_cpu { -ENOENT } else { -EINVAL });
        return_if!(self.entries == 0 || d.0.is_empty() || v.is_null(), -EINVAL);
        let dst = match self.slot(d, unsafe { read_key(k) }, cpu) {
            Ok(slot) => slot,
            Err(rc) if rc == -ENOENT => return -E2BIG,
            Err(rc) => return rc,
        };
        return_if!(flags == 1, -EEXIST);
        let store = |off, n| unsafe { atomic_store_bytes(dst.add(off), v.add(off), n) };
        self.copy_parts(all, store);
        0
    }
}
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
    pub(crate) unsafe fn fd_store(&self, d: ShmSlice, k: Key, value: Option<Key>) -> i64 {
        let kind = self.ty;
        let slot = some_or_return!(self.fd_slot(d, unsafe { read_key(k) }), -EINVAL);
        let entry = match value {
            None => -1,
            Some(p) if p.is_null() => return -EINVAL,
            Some(p) => match unsafe { read_key(p) } as i32 {
                fd if kind == PERF_EVENT_ARRAY => fd,
                fd if crate::is_program(fd) => prog_entry(fd),
                fd => status!(prog_id(fd)),
            },
        };
        slot.store(entry, Release);
        if kind == PROG_ARRAY {
            bump_generation();
        }
        0
    }
}
pub(crate) fn descriptor(fd: i32, err: &mut i32) -> Data {
    let dst = scratch();
    return_if!(dst.is_null(), fail(err, -crate::sys::ENOSPC));
    unsafe { dst.write_unaligned(fd) };
    dst.cast()
}
