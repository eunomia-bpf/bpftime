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
impl MapPlan {
    #[inline(always)]
    pub(crate) fn slot(&self, d: ShmSlice, key: u32, cpu: i32) -> Result<Data, i64> {
        let size = self.size as usize;
        return_if!(size == 0, Err(-EINVAL));
        return_if!(key >= self.entries || d.0.is_empty(), Err(-ENOENT));
        let off = self.slot_offset(key, cpu)?;
        return_if!(d.0.len().saturating_sub(off) < size, Err(-EINVAL));
        Ok(d.ptr().wrapping_add(off))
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
        let silent = matches!(kind, ARRAY | ARRAY_OF_MAPS) || kind == PERCPU_ARRAY && cpu == -1;
        let err = if silent { &mut 0 } else { err };
        if matches!(kind, ARRAY | PERCPU_ARRAY) {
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
        let dst = self.slot(d, unsafe { read_key(k) }, cpu);
        let dst = status!(dst.map_err(|e| if e == -ENOENT { -E2BIG } else { e }));
        return_if!(flags == 1, -EEXIST);
        let store = |off, n| unsafe { atomic_store_bytes(dst.add(off), v.add(off), n) };
        self.copy_parts(all, store);
        0
    }
}
/// # Safety
/// Supply a readable key (or null) and a writable output word.
pub unsafe fn next_array_key(key: Key, out: Data, n: u32) -> Result<Data, i32> {
    return_if!(out.is_null(), Err(-EINVAL as i32));
    let index = unsafe { read_key(key) };
    // Out-of-range restarts at 0; only the last index reports -ENOENT.
    let next = if index >= n { 0 } else { index + 1 };
    return_if!(next != 0 && next == n, Err(-ENOENT as i32));
    unsafe { out.cast::<u32>().write_unaligned(next) };
    Ok(out)
}
pub(crate) unsafe fn next_key(m: &crate::sys::View<'_, crate::Slab>, key: Key, out: Data) -> i64 {
    let n = m.plan.entries;
    if m.plan.backend != STACK_TRACE {
        return unsafe { next_array_key(key, out, n) }.map_or_else(i64::from, |_| 0);
    }
    return_if!(out.is_null(), -EINVAL);
    let index = unsafe { read_key(key) };
    return_if!(!key.is_null() && index >= n, -ENOENT);
    let start = index.wrapping_add(1); // A null key starts at zero.
    let found = (start..n).find(|&i| !super::stack_trace::lookup(m, i).is_null());
    let next = some_or_return!(found, -ENOENT);
    unsafe { out.cast::<u32>().write_unaligned(next) };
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
