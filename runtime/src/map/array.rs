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
use crate::{bump_generation, my_sched_getcpu, MapPlan};
use core::{
    ptr::null_mut,
    sync::atomic::{AtomicI32, Ordering::*},
};
const fn prog_entry(fd: i32) -> i32 {
    (-2i32).wrapping_sub(fd)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
pub fn stride(value_size: u32) -> usize {
    (value_size as usize + 7) & !7
}
impl MapPlan {
    #[inline(always)]
    fn slot<'a>(&self, d: ShmSlice<'a>, key: u32, cpu: u32) -> Result<ShmSlice<'a>, i64> {
        let per_cpu = self.ty == PERCPU_ARRAY;
        return_if!(self.size == 0 || per_cpu && cpu >= self.slots, Err(-EINVAL));
        return_if!(key >= self.entries || d.0.is_empty(), Err(-ENOENT));
        let width = self.width();
        let off = key as usize * width + cpu as usize * stride(self.size) * usize::from(per_cpu);
        let s = d.range(off, if cpu == 0 { width } else { self.size as usize });
        (!s.0.is_empty()).then_some(s).ok_or(-EINVAL)
    }
    fn fd_slot<'a>(&self, d: ShmSlice<'a>, key: u32) -> Option<&'a AtomicI32> {
        return_if!(self.ty != ARRAY_OF_MAPS && key > i32::MAX as u32, None);
        let slot = self.slot(d, key, 0).ok()?;
        return_if!(
            slot.0.len() != 4 || !slot.ptr().cast::<i32>().is_aligned(),
            None
        );
        // The plan reserves aligned, four-byte descriptor entries.
        Some(unsafe { AtomicI32::from_ptr(slot.ptr().cast()) })
    }
    pub(crate) unsafe fn array_lookup(&self, d: ShmSlice, k: Key, cpu: i32, err: &mut i32) -> Data {
        let key = unsafe { read_key(k) };
        let kind = self.ty;
        let mut ignored = 0;
        if matches!(kind, ARRAY | PERCPU_ARRAY) {
            return_if!(kind == PERCPU_ARRAY && k.is_null(), fail(err, -ENOENT));
            let cpu = if kind == ARRAY || cpu == -1 {
                0
            } else if cpu == i32::MIN {
                my_sched_getcpu()
            } else {
                cpu
            };
            return match self.slot(d, key, cpu as u32) {
                Ok(s) => s.ptr(),
                Err(e) if kind == PERCPU_ARRAY => fail(err, e),
                _ => null_mut(),
            };
        }
        let err = if kind == ARRAY_OF_MAPS {
            &mut ignored
        } else {
            err
        };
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
        return_if!(
            fd < 0 || entry < -1 && !crate::is_program(fd),
            fail(err, -ENOENT)
        );
        descriptor(fd, err)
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
    pub(crate) unsafe fn array_update(
        &self,
        d: ShmSlice,
        k: Key,
        v: Key,
        f: u64,
        sys: bool,
    ) -> i64 {
        let kind = self.ty;
        return_if!(matches!(kind, PERF_EVENT_ARRAY | PROG_ARRAY), unsafe {
            self.fd_store(d, k, Some(v))
        });
        return_if!(kind == ARRAY_OF_MAPS && (!sys || f != 0), -EINVAL);
        let per_cpu = kind == PERCPU_ARRAY;
        let all = per_cpu && sys;
        return_if!(all && (k.is_null() || self.ncpu > self.slots), -EINVAL);
        let cpu = if per_cpu && !sys {
            my_sched_getcpu()
        } else {
            0
        };
        let flags = f as u32;
        return_if!(flags > 2, -EINVAL);
        return_if!(k.is_null(), if per_cpu { -ENOENT } else { -EINVAL });
        return_if!(self.entries == 0 || d.0.is_empty() || v.is_null(), -EINVAL);
        let dst = match self.slot(d, unsafe { read_key(k) }, cpu as u32) {
            Ok(slot) => slot,
            Err(rc) if rc == -ENOENT => return -E2BIG,
            Err(rc) => return rc,
        };
        return_if!(flags == 1, -EEXIST);
        let store = |off, n| unsafe { atomic_store_bytes(dst.ptr().add(off), v.add(off), n) };
        if all {
            self.cpu_parts(store)
        } else {
            store(0, self.size as usize)
        }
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
        return_if!(!matches!(kind, PERF_EVENT_ARRAY | PROG_ARRAY), -EINVAL);
        let slot = some_or_return!(self.fd_slot(d, unsafe { read_key(k) }), -EINVAL);
        let entry = if let Some(value) = value {
            return_if!(value.is_null(), -EINVAL);
            let v = unsafe { read_key(value) } as i32;
            match kind {
                PERF_EVENT_ARRAY => v,
                _ if crate::is_program(v) => prog_entry(v),
                _ => status!(prog_id(v)),
            }
        } else {
            -1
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
