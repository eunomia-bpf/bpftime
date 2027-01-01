// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Resolve map families, access policy, userspace sizing, and slab dispatch.
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use super::{array, hash, Data, Key};
use crate::shm::lock::ShmLock;
use crate::shm::segment::{self, Trie};
use crate::sys::{
    fail, platform, Input, ShmSlice, View, E2BIG, EFAULT, EINVAL, ENOENT, ENOMEM, ENOTSUP,
    EOPNOTSUPP, EPERM,
};
use crate::*;
use core::ptr::NonNull;
use core::slice::from_raw_parts_mut;
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicU8, Ordering::*};
pub(crate) const HASH: i32 = 1;
pub const ARRAY: i32 = 2;
pub const PROG_ARRAY: i32 = 3;
pub(crate) const PERF_EVENT_ARRAY: i32 = 4;
pub(crate) const PERCPU_HASH: i32 = 5;
pub(crate) const PERCPU_ARRAY: i32 = 6;
pub(crate) const STACK_TRACE: i32 = 7;
pub(crate) const LRU_HASH: i32 = 9;
pub(crate) const LRU_PERCPU_HASH: i32 = 10;
pub(crate) const LPM_TRIE: i32 = 11;
pub(crate) const ARRAY_OF_MAPS: i32 = 12;
pub(crate) const HASH_OF_MAPS: i32 = 13;
pub(crate) const QUEUE: i32 = 22;
pub(crate) const STACK: i32 = 23;
pub const RINGBUF: i32 = 27;
pub(crate) const BLOOM_FILTER: i32 = 30;
// Map type offsets for kernel-backed (1001/1002/1004/1006) and GPU maps (1501..=1527).
pub(crate) const KERNEL_USER_ARRAY: i32 = 1002;
// Preserve the shared plan tag for the device family (first map type).
pub(crate) const DEVICE_MAP: i32 = 1501;
pub const GPU_KERNEL_SHARED_ARRAY_MAP: i32 = 1504;
pub(crate) const MAP_TYPE_MAX: i32 = 2048;
// Extension callbacks own their state by id, without an SHM implementation pointer.
pub(crate) const EXTENSION: i32 = MAP_TYPE_MAX;
const RDONLY: u64 = 8;
const WRONLY: u64 = 16;
const FD_ACCESS: u64 = RDONLY | WRONLY;
pub fn is_gpu(t: i32) -> bool {
    matches!(t, DEVICE_MAP..=GPU_KERNEL_SHARED_ARRAY_MAP | 1512..=1513 | 1527)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
pub(crate) fn stride(size: u32) -> usize {
    (size as usize).next_multiple_of(8)
}
pub(crate) fn plan(a: MapAttr, page: usize, id: i32) -> Result<MapPlan, i32> {
    let (t, key, size, n, flags) = (a.ty, a.key_size, a.value_size, a.max_ents, a.flags);
    let mut plan = MapPlan::default();
    (plan.id, plan.ty, plan.key, plan.size, plan.entries) = (id, t, key, size, n);
    (plan.flags, plan.lru) = (flags, matches!(t, LRU_HASH | LRU_PERCPU_HASH));
    if matches!(t, PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH) {
        plan.ncpu = platform::bpftime_possible_cpus() as u32;
        plan.slots = (crate::bpftime_vcpu_slot_count() as u32).max(plan.ncpu);
    }
    // Map flags: 1=NO_PREALLOC, 2=NO_COMMON_LRU, 4=NUMA, 64=ZERO_SEED, 128|256=PROG_ACCESS.
    let bad = |ok: u64| {
        flags & !(4 | FD_ACCESS | 384 | ok) != 0
            || flags & FD_ACCESS == FD_ACCESS
            || flags & 384 == 384
    };
    let (invalid, empty) = (-EINVAL as i32, size == 0 || n == 0);
    if t == LRU_PERCPU_HASH {
        return_if!(bad(1 | 2 | 64), Err(invalid));
        // Preserve hashtab.c error precedence and the kernel's internal ENOTSUPP.
        return_if!(flags & 1 != 0, Err(-524));
        return_if!(flags & 2 != 0, Err(-ENOTSUP as i32));
        return_if!(empty || key == 0 || flags & 4 != 0, Err(invalid));
        let limit = 32768usize.checked_next_multiple_of(page).unwrap_or(0);
        return_if!(stride(size) > limit, Err(-E2BIG as i32));
    }
    plan.backend = match t {
        t if !(0..MAP_TYPE_MAX).contains(&t) => return Err(-EOPNOTSUPP as i32),
        // The syscall path copies exactly one 32-bit inner map id.
        HASH_OF_MAPS | ARRAY_OF_MAPS if size != 4 => return Err(invalid),
        PROG_ARRAY | PERF_EVENT_ARRAY if key != 4 || size != 4 => return Err(invalid),
        ARRAY | PERCPU_ARRAY | PERF_EVENT_ARRAY | PROG_ARRAY | ARRAY_OF_MAPS => ARRAY,
        HASH | PERCPU_HASH | LRU_HASH | LRU_PERCPU_HASH | HASH_OF_MAPS | DEVICE_MAP => HASH,
        QUEUE | STACK if key != 0 || empty || bad(0) => return Err(invalid),
        QUEUE | STACK => QUEUE,
        BLOOM_FILTER if key != 0 || empty || a.map_extra > 15 => return Err(invalid),
        RINGBUF if !n.is_power_of_two() => return Err(invalid),
        STACK_TRACE if key != 4 || !size.is_multiple_of(8) || n == 0 => return Err(invalid),
        1001 | KERNEL_USER_ARRAY | 1004 | 1006 => KERNEL_USER_ARRAY,
        t if is_gpu(t) => DEVICE_MAP,
        STACK_TRACE | RINGBUF | LPM_TRIE | BLOOM_FILTER => t,
        _ => EXTENSION,
    };
    let (count, w) = (n as usize, plan.width(plan.slots));
    plan.bytes = match plan.backend {
        ARRAY | QUEUE => count.checked_mul(w).ok_or(-E2BIG as i32)?,
        STACK_TRACE => count.checked_mul(size as usize + 8).ok_or(invalid)?,
        RINGBUF => 2 * (page + count),
        BLOOM_FILTER => {
            plan.hashes = (a.map_extra as u8).max(1) + 4 * u8::from(a.map_extra == 0);
            (BloomFilter::bits_needed(n, plan.hashes.into()) / 8) as usize
        }
        _ => 0,
    };
    Ok(plan)
}
impl MapPlan {
    // -1 requests the whole syscall value. Only helpers can select a private vCPU.
    #[inline(always)]
    pub(crate) fn slot_offset(&self, row: u32, cpu: i32) -> Result<usize, i64> {
        return_if!(self.slots == 0 && self.ty == PERCPU_ARRAY, Err(-EINVAL));
        return_if!(self.slots == 0, Ok(row as usize * self.size as usize));
        let cpu = match cpu {
            -1 => 0,
            i32::MIN => crate::my_sched_getcpu(),
            i => i,
        } as u32;
        return_if!(cpu >= self.slots, Err(-EINVAL));
        // The reservation covers entries * slots * stride.
        Ok((row as usize * self.slots as usize + cpu as usize) * stride(self.size))
    }
    #[inline(always)]
    pub(crate) fn width(&self, slots: u32) -> usize {
        // LP64, at most 1024 physical and 512 async slots per value.
        return_if!(slots == 0, self.size as usize);
        stride(self.size) * slots as usize
    }
    /// Validate fd access and select the map family for this operation.
    /// op: 0=lookup, 1=update, 2=delete, 3=lookup_and_delete, 4=next_key, 5=push, 6=peek, 7=pop.
    #[inline(always)]
    pub(crate) fn route(&self, op: u32, sys: bool, out: bool) -> Result<i32, i64> {
        const DENY: [u64; 8] = [
            WRONLY, RDONLY, RDONLY, FD_ACCESS, WRONLY, RDONLY, WRONLY, FD_ACCESS,
        ];
        let deny = *DENY.get(op as usize).ok_or(-EINVAL)?;
        return_if!(sys && self.flags & deny != 0, Err(-EPERM));
        let (b, t) = (self.backend, self.ty);
        match (b, op) {
            (_, 1 | 2) if !sys && matches!(t, ARRAY_OF_MAPS | HASH_OF_MAPS) => Err(-EINVAL),
            // Only lookups distinguish hash variants. Mutations share one striped table.
            (HASH, 0) if t == HASH_OF_MAPS => Ok(t),
            (HASH, 3) | (QUEUE, 3 | 6 | 7) if t != HASH_OF_MAPS => out.then_some(b).ok_or(-EINVAL),
            (QUEUE, 2 | 4) => Err(-EINVAL),
            (STACK_TRACE, 1) => Err(-ENOTSUP),
            (STACK_TRACE, 3) | (QUEUE, 5) | (BLOOM_FILTER, 5 | 6) => Ok(b),
            (_, 3 | 5..=7) => Err(-ENOTSUP),
            (BLOOM_FILTER, 0 | 2 | 4) => Err(-EOPNOTSUPP),
            _ => Ok(b),
        }
    }
}
pub(crate) fn value_size(t: i32, size: u32, ncpu: u32, gpu_threads: u64) -> Result<u32, i32> {
    let (width, count) = match t {
        PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH => (stride(size) as u64, u64::from(ncpu)),
        1502 | 1512 => (u64::from(size), gpu_threads),
        _ => return Ok(size),
    };
    let bytes = width.checked_mul(count).and_then(|n| u32::try_from(n).ok());
    bytes.ok_or(-EINVAL as i32)
}

type Slot = BoundedOnce<&'static dyn MapBackend>;
static BACKENDS: [Slot; 2] = [const { BoundedOnce::new() }; 2];
#[cfg(test)]
static EXT_SLOT: (AtomicI32, Slot) = (AtomicI32::new(-1), BoundedOnce::new());

/// Install the process-wide map backend (`device = true` for GPU, `false` for kernel-shared).
/// Returns false if a different backend already owns that slot.
pub fn register_map_backend(device: bool, backend_impl: &'static dyn MapBackend) -> bool {
    let cur = BACKENDS[usize::from(device)].get_or_init(|| backend_impl);
    cur.is_some_and(|&imp| core::ptr::addr_eq(imp, backend_impl))
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn register_extension_backend(map_type: i32, backend_impl: &'static dyn MapBackend) {
    EXT_SLOT.1 .0.store(0, Release);
    EXT_SLOT.0.store(map_type, Release);
    let _ = EXT_SLOT.1.get_or_init(|| backend_impl);
}
pub(crate) fn backend(device: bool) -> Option<&'static dyn MapBackend> {
    BACKENDS[usize::from(device)].get().copied()
}
pub fn poll_gpu_ringbuf(id: i32, mut emit: impl FnMut(&[u8])) -> i32 {
    match backend(true) {
        Some(device_backend) => device_backend.poll_ringbuf(id, &mut emit),
        None => -ENOTSUP as i32,
    }
}
fn map_backend(plan: &MapPlan) -> Option<&'static dyn MapBackend> {
    match plan.backend {
        DEVICE_MAP => backend(true),
        KERNEL_USER_ARRAY => backend(false),
        #[cfg(test)]
        EXTENSION if EXT_SLOT.0.load(Acquire) == plan.ty => EXT_SLOT.1.get().copied(),
        _ => None,
    }
}
pub(crate) fn create(header: &segment::Mapped, hdr: &mut Handler, fd: i32) -> Result<(), i32> {
    if hdr.id >= 0 {
        let (old, slab) = header.entry(hdr.id).ok_or(-sys::EBADF)?;
        (hdr.attr, hdr.name, hdr.ty) = (old.attr, old.name, old.ty);
        // A descriptor move must retain the original GPU allocation and IPC
        // handle. Only external descriptor-backed maps need a new binding.
        let ext = matches!(slab.plan.backend, EXTENSION | KERNEL_USER_ARRAY);
        if !ext && slab.plan.ty != GPU_KERNEL_SHARED_ARRAY_MAP {
            slab.refs.fetch_add(1, AcqRel);
            (hdr.offset, hdr.len) = (old.offset, old.len);
            return Ok(());
        }
    } else {
        hdr.id = 0;
    }
    let page = header.page.load(Relaxed);
    let plan = plan(hdr.attr, page, fd)?;
    // A backend may retry a smaller allocation until one reservation succeeds.
    let locks = match plan.backend {
        HASH => hash::STRIPES,
        LPM_TRIE | QUEUE | DEVICE_MAP => 1,
        _ => 0,
    };
    let align = if plan.backend == RINGBUF { page } else { 8 };
    let base = size_of::<Slab>() + locks * size_of::<ShmLock>();
    let offset = sys::align_up(base, align).ok_or(INVALID)?;
    let (mut slab, oom, unsup) = (None, -ENOMEM as i32, -EOPNOTSUPP as i32);
    let mut reserve = |bytes| {
        return_if!(slab.is_some(), Err(oom));
        let len = offset.checked_add(bytes).ok_or(oom)?;
        let off = header.allocate(len, page).ok_or(oom)?;
        let base = NonNull::new(header.offset(off)).ok_or(oom)?;
        let raw = unsafe { base.cast::<Slab>().as_mut() };
        (raw.refs, raw.offset, raw.locks) = (1.into(), offset, locks);
        raw.plan = MapPlan { bytes, ..plan };
        if plan.backend == BLOOM_FILTER && hdr.attr.flags & 64 == 0 {
            raw.seed = sys::bloom_seed();
        }
        // End the exclusive header borrow before projecting the trailing locks.
        let view = unsafe { View::<Slab>::from_region(base, len, 0) }.ok_or(oom)?;
        if view.locks().iter().any(|lock| !unsafe { lock.init() }) {
            view.discard();
            return Err(oom);
        }
        (hdr.offset, hdr.len) = (off, len);
        Ok(slab.insert(view).data())
    };
    // Size and initialize each private reservation together, before publication.
    let rc = match plan.backend {
        HASH => {
            let (dims, offs) = hash::layout(&plan)?;
            let base = NonNull::new(reserve(offs[4])?).ok_or(INVALID)?;
            hash::init(unsafe { base.cast().as_mut() }, dims, offs);
            hash::init_tables(slab.as_ref().and_then(View::hash_map))
        }
        LPM_TRIE => {
            let (tr, len) = Trie::layout(&plan).ok_or(INVALID)?;
            unsafe { reserve(len)?.cast::<Trie>().write(tr) };
            0
        }
        DEVICE_MAP | KERNEL_USER_ARRAY => {
            let imp = map_backend(&plan).ok_or(unsup)?;
            let mut alloc = |bytes| {
                return_if!(bytes > isize::MAX as usize, None);
                // Exclusive private reservation before publication.
                Some(unsafe { from_raw_parts_mut(reserve(bytes).ok()?, bytes) })
            };
            imp.create(fd, &hdr.attr, &mut alloc)
        }
        EXTENSION if !header.config().allow_non_buildin_map_types => return Err(unsup),
        EXTENSION => {
            reserve(0)?;
            map_backend(&plan).map_or(0, |imp| imp.create(fd, &hdr.attr, &mut |_| None))
        }
        _ => {
            reserve(plan.bytes)?;
            let init = matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY);
            let fds = init.then(|| slab.as_ref()?.descriptors(plan.ty)).flatten();
            for slot in fds.unwrap_or_default() {
                slot.store(-1, Relaxed);
            }
            0
        }
    };
    let view = slab.ok_or(if rc < 0 { rc } else { oom })?;
    return_if!(rc >= 0, Ok(()));
    view.discard();
    Err(rc)
}
fn release_ref(refs: &AtomicU32, destroy: impl FnOnce()) {
    if refs.fetch_sub(1, AcqRel) == 1 {
        destroy();
    }
}
pub(crate) fn release_map(slab: View<'_, Slab>) {
    // The final reference exclusively owns the backend allocation and its locks.
    release_ref(&slab.refs, || {
        let live = slab.plan.backend != DEVICE_MAP || slab.plan.bytes != 0;
        // Descriptors and links share the same view until the last release.
        if let Some(imp) = live.then(|| map_backend(&slab.plan)).flatten() {
            imp.destroy(slab.map_ref(slab.plan.id));
        }
        slab.discard();
    });
}
pub(crate) fn descriptor(fd: i32, err: &mut i32) -> Data {
    let cell = some_or_return!(sys::task::scratch_cell(), fail(err, -sys::ENOSPC));
    cell.set(fd);
    cell.as_ptr().cast()
}
// Project metadata while the descriptor is live. No borrow of the slab escapes.
#[inline(always)]
pub(crate) fn with_slab<T>(fd: i32, read: impl FnOnce(View<'_, Slab>) -> T) -> Option<T> {
    segment::mapped()?.entry(fd).map(|(_, slab)| read(slab))
}
impl<'a> View<'a, Slab> {
    fn map_ref(&self, fd: i32) -> MapRef<'a> {
        let (ty, storage) = (self.plan.ty, self.bytes().0);
        MapRef { fd, ty, storage }
    }
    fn discard(&self) {
        // destroy skips uninitialized locks on partial allocation failure.
        for lock in self.locks() {
            unsafe { lock.destroy() };
        }
        segment::deallocate(self.offset(0));
    }
    pub(crate) fn descriptors(&self, ty: i32) -> Option<&'a [AtomicI32]> {
        let count = self.plan.entries as usize;
        let ok = matches!(ty, PROG_ARRAY | PERF_EVENT_ARRAY | ARRAY_OF_MAPS) && self.plan.ty == ty;
        return_if!(!ok || self.plan.bytes != count * 4, None);
        // Descriptor arrays store aligned 32-bit entries.
        self.slice(self.offset, count)
    }
    #[inline(always)]
    fn hash_map(&self) -> Option<View<'_, hash::Map>> {
        self.payload::<hash::Map>()
            .filter(|m| m.slots_valid() && m.key_size == self.plan.key)
    }
    fn io_lens(&self, fd: i32, op: u32, sys: bool) -> (usize, usize) {
        let p = &self.plan;
        let klen = if matches!(p.backend, ARRAY | STACK_TRACE) {
            4
        } else {
            p.key as usize
        };
        let def = (klen, p.width(if sys || op != 1 { p.ncpu } else { 0 }));
        let (k, v) = map_backend(p).map_or(def, |imp| imp.sizes(self.map_ref(fd), p.key, p.size));
        (k, if op == 4 { k } else { v })
    }
    fn backend_access(
        &self,
        (fd, op, fl): (i32, u32, u64),
        key: Option<Input<'_>>,
        out: Option<ShmSlice<'_>>,
    ) -> Result<Data, i64> {
        let (imp, map, val) = (
            map_backend(&self.plan).ok_or(-EOPNOTSUPP)?,
            self.map_ref(fd),
            out.map(ShmSlice::input),
        );
        let res = with_bytes(key, |ks| match op {
            0 => imp.access(map, ks, MapOp::Lookup),
            1 => with_bytes(val, |vs| imp.access(map, ks, MapOp::Update(vs, fl))),
            4 => sys::os::with_scratch(out.map_or(0, |dst| dst.0.len()), |buf| {
                let slice = imp.access(map, ks, MapOp::NextKey(buf))?;
                if let Some(dst) = out {
                    dst.store(buf);
                }
                Ok(slice)
            })
            .map_err(i64::from)?,
            _ => imp.access(map, ks, MapOp::Delete),
        });
        res.map(|slice| slice.as_ptr().cast_mut().cast())
    }
    fn apply_safe(
        &self,
        (id, op, fl, sys): (i32, u32, u64, bool),
        key_in: Option<Input<'_>>,
        out: Option<ShmSlice<'_>>,
        prev: Option<ShmSlice<'_>>,
    ) -> i64 {
        let fam = status!(self.plan.route(op, sys, out.is_some()));
        let (plan, val_in) = (&self.plan, out.map(ShmSlice::input));
        match fam {
            KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION => self
                .backend_access((id, op, fl), key_in, out)
                .err()
                .unwrap_or(0),
            ARRAY | STACK_TRACE if op == 4 => array::next_key(self, key_u32(key_in), out),
            ARRAY if matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY | ARRAY_OF_MAPS) => {
                return_if!(plan.ty == ARRAY_OF_MAPS && (op != 1 || fl != 0), -EINVAL);
                array::fd_store(self, key_u32(key_in), op == 1, key_u32(val_in), prev)
            }
            ARRAY if op == 1 => plan.update(self.bytes(), key_u32(key_in), val_in, fl, sys),
            HASH => {
                let this = some_or_return!(self.hash_map(), -EINVAL);
                if op == 4 {
                    return this.next_key(key_in, some_or_return!(out, -EINVAL)) as i64;
                }
                let (upd, all) = (op == 1, sys || op != 1);
                let masked = if plan.slots == 0 {
                    fl
                } else {
                    fl as u32 as u64
                };
                // Private vCPU slots never cross the syscall boundary.
                let off = status!(plan.slot_offset(0, if all { -1 } else { i32::MIN }));
                let width = plan.width(if all { plan.ncpu } else { 0 });
                let key = some_or_return!(key_in, if upd { -EINVAL } else { -ENOENT });
                let bad = upd && (masked > 2 || val_in.is_none());
                return_if!(bad || off + width > this.value_size as usize, -EINVAL);
                let change = val_in.filter(|_| upd).map(|v| (v, masked));
                let dst = if upd { prev } else { prev.or(out) };
                this.mutate(self.locks(), key, change, dst, (off, width), sys)
            }
            LPM_TRIE => {
                let trie = some_or_return!(Trie::at(self), -EINVAL);
                if op == 4 {
                    return_if!(key_in.is_some(), -ENOENT);
                    return trie.write_first(some_or_return!(out, -EINVAL)) as i64;
                }
                let _guard = status!(self.writer(sys));
                let key = some_or_return!(key_in, -EINVAL);
                return_if!(op == 1 && val_in.is_none(), -EINVAL);
                trie.modify(key, val_in.filter(|_| op == 1).map(|val| (val, fl)))
            }
            QUEUE => self.queue(val_in, out, op, fl, sys).err().unwrap_or(0),
            STACK_TRACE => key_u32(key_in).map_or(-EINVAL, |idx| hash::remove_row(self, idx, out)),
            BLOOM_FILTER => BloomFilter {
                bits: self.bytes(),
                nr_hashes: plan.hashes.into(),
                seed: self.seed,
                algo: 1,
            }
            .apply(some_or_return!(val_in, -EINVAL), (op != 6).then_some(fl)),
            ARRAY => -EINVAL,
            _ => -EOPNOTSUPP,
        }
    }
    #[inline(always)]
    fn lookup_in(&self, fd: i32, key_in: Option<Input<'_>>, cpu: i32, err: &mut i32) -> Data {
        let (plan, sys) = (&self.plan, cpu == -1);
        let fam = match plan.route(0, sys, false) {
            Ok(fam) => fam,
            Err(rc) => return fail(err, rc),
        };
        match fam {
            KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION => {
                let target = if fam == EXTENSION { err } else { &mut 0 };
                self.backend_access((fd, 0, 0), key_in, None)
                    .unwrap_or_else(|rc| fail(target, rc))
            }
            ARRAY => {
                let idx = key_u32(key_in).unwrap_or(u32::MAX);
                plan.lookup(self.bytes(), self.descriptors(plan.ty), idx, cpu, err)
            }
            HASH => {
                let local = !sys && plan.slots != 0;
                return_if!(local && key_in.is_none(), fail(err, -ENOENT));
                let off = some_or_return!(plan.slot_offset(0, cpu).ok(), fail(err, -EINVAL));
                let (map, key) = some_or_return!(self.hash_map().zip(key_in), Data::default());
                let base = map.lookup_entry(key, None, !sys || plan.slots == 0);
                return_if!(local && base.is_null(), fail(err, -ENOENT));
                base.wrapping_add(off)
            }
            HASH_OF_MAPS => {
                let (map, key) = some_or_return!(self.hash_map().zip(key_in), Data::default());
                let buf = [const { AtomicU8::new(0) }; 4];
                let hit = map.lookup_entry(key, Some(ShmSlice(&buf)), false);
                let inner = i32::from_ne_bytes(buf.map(AtomicU8::into_inner));
                return_if!(hit.is_null() || inner == 0, Data::default());
                return_if!(!sys, inner as usize as Data);
                descriptor(inner, &mut 0)
            }
            LPM_TRIE => {
                let trie = some_or_return!(Trie::at(self), fail(err, -EINVAL));
                trie.longest(some_or_return!(key_in, fail(err, -EINVAL)), err)
            }
            QUEUE => self.queue(None, None, 0, 0, sys).unwrap_or_default(),
            STACK_TRACE => {
                key_u32(key_in).map_or(Data::default(), |idx| hash::lookup_row(self, idx).cast())
            }
            _ => fail(err, -EOPNOTSUPP),
        }
    }
    fn copy_lookup(&self, src: Option<ShmSlice<'_>>, err: i32, dst: Option<ShmSlice<'_>>) -> i32 {
        let src = some_or_return!(src, if err < 0 { err } else { MISSING });
        let dst = some_or_return!(dst, -EFAULT as i32);
        if self.plan.ty == PERCPU_ARRAY {
            return_if!(dst.0.len() != self.plan.width(self.plan.ncpu), INVALID);
            self.plan.copy_value(true, src.input(), dst);
        } else {
            dst.copy(src.input());
        }
        0
    }
}
fn key_u32(inp: Option<Input<'_>>) -> Option<u32> {
    Some(u32::from_ne_bytes(*inp?.word().first_chunk()?))
}
fn with_bytes<R>(
    inp: Option<Input<'_>>,
    run: impl FnOnce(Option<&[u8]>) -> Result<R, i64>,
) -> Result<R, i64> {
    match inp {
        None => run(None),
        Some(Input::Local(slice)) => run(Some(slice)),
        Some(src @ Input::Shared(atoms)) => sys::os::with_scratch(atoms.len(), |buf| {
            src.read(0, buf);
            run(Some(buf))
        })
        .map_err(i64::from)?,
    }
}
/// Advance to the first key into `next`, then look up the resulting key in one slab borrow.
#[inline(always)]
pub fn map_next_val(fd: i32, next: &mut [u8], sys: bool) -> Option<Data> {
    with_slab(fd, |slab| {
        let dst = next.get_mut(..slab.io_lens(fd, 4, sys).0)?;
        let rc = slab.apply_safe((fd, 4, 0, sys), None, Some(ShmSlice::from_mut(dst)), None);
        (rc == 0).then(|| slab.lookup_in(fd, Some(Input::Local(dst)), i32::MIN, &mut 0))
    })?
}
/// Atomically update or delete an outer-map entry and return the previous inner fd.
pub fn map_swap(fd: i32, key: Option<&[u8]>, new_fd: Option<i32>, flags: u64) -> Result<i32, i32> {
    with_slab(fd, |slab| {
        let (op, mut old) = (if new_fd.is_some() { 1 } else { 2 }, [0u8; 4]);
        let mut raw = new_fd.unwrap_or(0).to_ne_bytes();
        let klen = slab.plan.key as usize;
        let key_in = key.and_then(|src| src.get(..klen)).map(Input::Local);
        let val = new_fd.map(|_| ShmSlice::from_mut(&mut raw));
        let prev = Some(ShmSlice::from_mut(&mut old));
        let rc = slab.apply_safe((fd, op, flags, true), key_in, val, prev);
        (rc == 0).then(|| i32::from_ne_bytes(old)).ok_or(rc as i32)
    })
    .unwrap_or(Err(MISSING))
}
/// # Safety
/// `key` must be valid for the map's key size (or null when the map type allows it).
#[inline(always)]
pub unsafe fn map_lookup(fd: i32, key: Key, cpu: i32, err: &mut i32) -> Data {
    with_slab(fd, |slab| {
        let klen = slab.io_lens(fd, 0, cpu == -1).0;
        let key_in = (!key.is_null()).then(|| unsafe { Input::new(key, klen) });
        slab.lookup_in(fd, key_in, cpu, err)
    })
    .unwrap_or_default()
}
/// # Safety
/// `key` and `val` must be valid for the map's key/value layout for the requested `op`.
#[inline(always)]
pub unsafe fn map_apply(id: i32, op: u32, key: Key, val: Data, fl: u64, sys: bool) -> i64 {
    with_slab(id, |slab| {
        let (klen, vlen) = slab.io_lens(id, op, sys);
        let key_in = (!key.is_null()).then(|| unsafe { Input::new(key, klen) });
        let out = (!val.is_null()).then(|| unsafe { ShmSlice::new(val, vlen) });
        slab.apply_safe((id, op, fl, sys), key_in, out, None)
    })
    .unwrap_or(-ENOENT)
}
pub fn bpftime_map_storage(fd: i32) -> Data {
    with_map_storage(fd, |map_ref| map_ref.storage.as_ptr().cast_mut().cast()).unwrap_or_default()
}
pub fn with_map_storage<T>(fd: i32, read: impl FnOnce(MapRef<'_>) -> T) -> Option<T> {
    let live = |plan: &MapPlan| plan.backend != DEVICE_MAP || plan.bytes != 0;
    with_slab(fd, |slab| live(&slab.plan).then(|| read(slab.map_ref(fd))))?
}
pub fn with_map_lock<T>(fd: i32, index: usize, use_lock: impl FnOnce(&ShmLock) -> T) -> Option<T> {
    with_slab(fd, |slab| slab.locks().get(index).map(use_lock))?
}
#[inline(always)]
pub fn ring_view(fd: i32) -> RingView {
    with_slab(fd, |slab| {
        let page = (slab.plan.bytes / 2).saturating_sub(slab.plan.entries as usize);
        let ok = slab.plan.ty == RINGBUF && page >= 8 + size_of::<shm::ring::Claims>();
        return_if!(!ok || page & 7 != 0, RingView::default());
        let base = slab.data();
        RingView {
            data: base.wrapping_add(2 * page),
            tail: base.cast(),
            head: base.wrapping_add(page).cast(),
            cap: slab.plan.entries,
        }
    })
    .unwrap_or_default()
}
pub fn map_value_size(fd: i32) -> Result<u32, i32> {
    let (hdr, slab) = segment::mapped().ok_or(MISSING)?.entry(fd).ok_or(MISSING)?;
    let plan = slab.plan;
    if let Some(dev) = backend(true).filter(|_| plan.backend == DEVICE_MAP && plan.bytes != 0) {
        let len = dev.sizes(slab.map_ref(fd), plan.key, plan.size).1;
        return u32::try_from(len).map_err(|_| INVALID);
    }
    value_size(plan.ty, plan.size, plan.ncpu, hdr.attr.gpu_thread_count)
}
pub fn bpftime_map_refs(fd: i32) -> u32 {
    with_slab(fd, |slab| slab.refs.load(Acquire)).unwrap_or(0)
}
pub fn shared_perf_event_output(fd: i32, data: &[u8]) -> i32 {
    let emit = |slab: sys::View<'_, Slab>| {
        let out = |be: &dyn MapBackend| be.output(slab.bytes().0, data);
        (slab.plan.ty == 1004).then(|| backend(false).map_or(-sys::ENOTSUP as i32, out))
    };
    with_slab(fd, emit).flatten().unwrap_or(INVALID)
}
/// Copy a syscall result while matching the shared slot's atomic widths.
/// # Safety
/// `key` must be valid for the map's key size (or null) and `out` must be writable for `len` bytes.
pub unsafe fn map_lookup_copy(fd: i32, key: Key, out: Data, len: usize) -> i32 {
    let mut err = 0;
    let raw = unsafe { lookup(fd, key, -1, &mut err) };
    let slice = |ptr: Data| (!ptr.is_null()).then(|| unsafe { ShmSlice::new(ptr, len) });
    with_slab(fd, |slab| slab.copy_lookup(slice(raw), err, slice(out))).unwrap_or(MISSING)
}
// Lock-free stack traces over caller-owned storage with aligned frame slices.
pub(crate) fn hash_frames(frames: &[u64]) -> u64 {
    let mix = |seed: u64, val: u64| {
        let mixed = val.wrapping_add(0x9e3779b97f4a7c15);
        seed ^ mixed.wrapping_add(seed << 6).wrapping_add(seed >> 2)
    };
    let init = mix(0, frames.len() as u64);
    frames.iter().fold(init, |seed, &val| mix(seed, val))
}
pub(crate) fn fill_stack_trace(slab: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    let cap = u64::from(slab.plan.entries);
    let id = hash_frames(frames).checked_rem(cap).unwrap_or(0) as u32;
    slab.fill_row(id, frames, flags & 512 != 0, flags & 1024 != 0)
}
#[test]
fn op_policy_and_value_sizing() {
    for (op, ty, backend, flags, sys, out, error) in [
        (0, HASH, HASH, WRONLY, true, false, EPERM),
        (1, ARRAY_OF_MAPS, ARRAY, 0, false, true, EINVAL),
        (3, HASH_OF_MAPS, HASH, 0, true, true, ENOTSUP),
        (3, HASH, HASH, 0, true, false, EINVAL),
        (7, BLOOM_FILTER, BLOOM_FILTER, 0, false, true, ENOTSUP),
    ] {
        let plan = MapPlan {
            ty,
            backend,
            flags,
            ..MapPlan::default()
        };
        assert_eq!(plan.route(op, sys, out), Err(-error));
    }
    assert_eq!(value_size(PERCPU_ARRAY, 5, 4, 0), Ok(32));
    assert_eq!(value_size(1502, 8, 0, 16), Ok(128));
    let invalid = Err(-EINVAL as i32);
    assert_eq!(value_size(PERCPU_ARRAY, u32::MAX, 2, 0), invalid);
    assert_eq!(value_size(1502, 8, 0, u64::MAX), invalid);
    let (refs, mut releases) = (AtomicU32::new(3), 0);
    // Original descriptor, duplicate, then the retained link.
    for expected in [0, 0, 1] {
        release_ref(&refs, || releases += 1);
        assert_eq!(releases, expected);
    }
}
