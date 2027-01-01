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
#![forbid(unsafe_code)]
use super::{dispatch::*, Data};
use crate::sys::{fail, Input, ShmSlice, View, E2BIG, EBADF, EEXIST, EINVAL, ENOENT};
use crate::{bump_generation, descriptor, MapPlan, Slab};
use core::sync::atomic::{Ordering::*, *};
// Userspace program fds are encoded below the empty-entry sentinel (-1).
const fn prog_entry(fd: i32) -> i32 {
    (-2i32).wrapping_sub(fd)
}
impl MapPlan {
    #[inline(always)]
    pub(crate) fn slot(&self, data: ShmSlice, key: u32, cpu: i32) -> Result<Data, i64> {
        self.slot_off(data.0.len(), key, cpu)
            .map(|off| data.ptr().wrapping_add(off))
    }
    #[inline(always)]
    fn slot_off(&self, len: usize, key: u32, cpu: i32) -> Result<usize, i64> {
        return_if!(self.size == 0, Err(-EINVAL));
        return_if!(key >= self.entries || len == 0, Err(-ENOENT));
        let off = self.slot_offset(key, cpu)?;
        return_if!(len.saturating_sub(off) < self.size as usize, Err(-EINVAL));
        Ok(off)
    }
    // A syscall includes padding. Keep its atomic widths identical to a
    // helper accessing just the value in one CPU slot.
    pub(crate) fn copy_value(&self, all: bool, src: Input<'_>, dst: ShmSlice<'_>) {
        let (size, width) = (self.size as usize, stride(self.size));
        let put = |off, len| {
            let out = dst.range(off, len);
            match src {
                Input::Local(bytes) => out.store(bytes.get(off..off + len).unwrap_or_default()),
                Input::Shared(atoms) => out.copy(ShmSlice(atoms).range(off, len).input()),
            }
        };
        return_if!(!all, put(0, size));
        return_if!(width == size, put(0, width * self.ncpu as usize));
        for idx in 0..self.ncpu as usize {
            put(idx * width, size);
            put(idx * width + size, width - size);
        }
    }
    #[inline(always)]
    pub(crate) fn lookup(
        &self,
        data: ShmSlice,
        slots: Option<&[AtomicI32]>,
        key: u32,
        cpu: i32,
        err: &mut i32,
    ) -> Data {
        let kind = self.ty;
        let silent = matches!(kind, ARRAY | ARRAY_OF_MAPS) || kind == PERCPU_ARRAY && cpu == -1;
        let err = if silent { &mut 0 } else { err };
        if matches!(kind, ARRAY | PERCPU_ARRAY) {
            return self.slot(data, key, cpu).unwrap_or_else(|rc| fail(err, rc));
        }
        // The plan reserves aligned, four-byte descriptor entries.
        let ok = kind == ARRAY_OF_MAPS || key <= i32::MAX as u32;
        let slot = ok.then(|| slots?.get(key as usize)).flatten();
        let slot = some_or_return!(slot, fail(err, -EINVAL));
        return_if!(kind == PERF_EVENT_ARRAY, slot.as_ptr().cast());
        let entry = slot.load(Acquire);
        if kind == ARRAY_OF_MAPS {
            return_if!(cpu != -1 || entry == 0, entry as isize as Data);
            return descriptor(entry, err);
        }
        let id = some_or_return!(decode_prog(entry), fail(err, -ENOENT));
        descriptor(id, err)
    }
    pub(crate) fn update(
        &self,
        data: ShmSlice,
        key: Option<u32>,
        val: Option<Input<'_>>,
        flags: u64,
        sys: bool,
    ) -> i64 {
        let (per_cpu, all) = (self.ty == PERCPU_ARRAY, self.ty == PERCPU_ARRAY && sys);
        let bad = (all && (key.is_none() || self.ncpu > self.slots)) || flags as u32 > 2;
        return_if!(bad, -EINVAL);
        let key = some_or_return!(key, if per_cpu { -ENOENT } else { -EINVAL });
        let val = val.filter(|_| self.entries != 0 && !data.0.is_empty());
        let val = some_or_return!(val, -EINVAL);
        let res = self.slot_off(data.0.len(), key, if sys { -1 } else { i32::MIN });
        let base = status!(res.map_err(|err| if err == -ENOENT { -E2BIG } else { err }));
        return_if!(flags as u32 == 1, -EEXIST);
        self.copy_value(
            all,
            val,
            data.range(base, self.width(if all { self.ncpu } else { 0 })),
        );
        0
    }
}
pub(crate) fn decode_prog(entry: i32) -> Option<i32> {
    let fd = match entry {
        -1 => -1,
        0.. => backend(false).map_or(-1, |imp| imp.prog_fd(entry as u32) as i32),
        _ => prog_entry(entry),
    };
    (fd >= 0 && (entry >= -1 || crate::is_program(fd))).then_some(fd)
}
pub(crate) fn fd_store(
    slab: &View<'_, Slab>,
    key: Option<u32>,
    upd: bool,
    val: Option<u32>,
    prev: Option<ShmSlice<'_>>,
) -> i64 {
    let (kind, idx) = (slab.plan.ty, some_or_return!(key, -EINVAL));
    let is_outer = kind == ARRAY_OF_MAPS;
    let bad = (upd && val.is_none()) || (is_outer && slab.plan.entries == 0);
    return_if!(bad, -EINVAL);
    let slot =
        (is_outer || idx <= i32::MAX as u32).then(|| slab.descriptors(kind)?.get(idx as usize));
    let slot = some_or_return!(slot.flatten(), if is_outer { -E2BIG } else { -EINVAL });
    let entry = match (upd, val) {
        (false, _) => -1,
        (true, None) => return -EINVAL,
        (true, Some(fd)) if matches!(kind, PERF_EVENT_ARRAY | ARRAY_OF_MAPS) => fd as i32,
        (true, Some(fd)) if crate::is_program(fd as i32) => prog_entry(fd as i32),
        (true, Some(fd)) => {
            let err = Err(-i64::from(EBADF));
            status!(backend(false).map_or(err, |imp| imp.prog_id(fd as i32)))
        }
    };
    let old = slot.swap(entry, AcqRel);
    if let Some(dst) = prev {
        dst.store(&old.to_ne_bytes());
    }
    if kind == PROG_ARRAY {
        bump_generation();
    }
    0
}
pub(crate) fn next_key(slab: &View<'_, Slab>, key: Option<u32>, out: Option<ShmSlice<'_>>) -> i64 {
    let dst = some_or_return!(out, -EINVAL);
    let (entries, index) = (slab.plan.entries, key.unwrap_or(u32::MAX));
    let next = if slab.plan.backend == STACK_TRACE {
        return_if!(key.is_some() && index >= entries, -ENOENT);
        let start = index.wrapping_add(1); // A null key starts at zero.
        let hit = (start..entries).find(|&idx| !super::hash::lookup_row(slab, idx).is_null());
        some_or_return!(hit, -ENOENT)
    } else {
        // Out-of-range restarts at 0; only the last index reports -ENOENT; empty
        // slots are still visited.
        let cand = if index >= entries { 0 } else { index + 1 };
        some_or_return!((cand == 0 || cand < entries).then_some(cand), -ENOENT)
    };
    dst.store(&next.to_ne_bytes());
    0
}
