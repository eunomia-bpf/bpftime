// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Resolve map families, access policy, userspace sizing, and slab dispatch.
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use super::{array, hash, Data, Key};
use crate::shm::{
    lock::ShmLock,
    segment::{self, Trie},
};
use crate::sys::{
    fail, platform, read_key, Input, ShmSlice, View, E2BIG, EFAULT, EINVAL, ENOENT, ENOMEM,
    ENOTSUP, EOPNOTSUPP, EPERM,
};
use crate::*;
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{AtomicI32, AtomicU32, Ordering::*};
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
        plan.slots = (platform::bpftime_vcpu_slot_count() as u32).max(plan.ncpu);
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
            let extra = a.map_extra as u8;
            plan.hashes = if extra == 0 { 5 } else { extra };
            (super::bloom_filter::bits_needed(n, plan.hashes.into()) / 8) as usize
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
            i32::MIN => platform::my_sched_getcpu(),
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

struct Slot(AtomicU32, Bss<Option<&'static dyn MapBackend>>);
impl Slot {
    fn install(&self, imp: &'static dyn MapBackend) -> bool {
        let put = || {
            unsafe { *self.1 .0.get() = Some(imp) };
            true
        };
        init_once(&self.0, || false, put);
        self.get().is_some_and(|cur| core::ptr::addr_eq(cur, imp))
    }
    fn get(&self) -> Option<&'static dyn MapBackend> {
        (self.0.load(Acquire) == 2).then(|| unsafe { *self.1 .0.get() })?
    }
}
static BACKENDS: [Slot; 2] = [const { Slot(AtomicU32::new(0), Bss::new(None)) }; 2];
#[cfg(test)]
static EXT_SLOT: (AtomicI32, Slot) = (AtomicI32::new(-1), Slot(AtomicU32::new(0), Bss::new(None)));

/// Install the process-wide map backend (`device = true` for GPU, `false` for kernel-shared).
/// Returns false if a different backend already owns that slot.
pub fn register_map_backend(device: bool, backend_impl: &'static dyn MapBackend) -> bool {
    BACKENDS[usize::from(device)].install(backend_impl)
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn register_extension_backend(map_type: i32, backend_impl: &'static dyn MapBackend) {
    EXT_SLOT.1 .0.store(0, Release);
    EXT_SLOT.0.store(map_type, Release);
    EXT_SLOT.1.install(backend_impl);
}
pub(crate) fn backend(device: bool) -> Option<&'static dyn MapBackend> {
    BACKENDS[usize::from(device)].get()
}
fn map_backend(plan: &MapPlan) -> Option<&'static dyn MapBackend> {
    match plan.backend {
        DEVICE_MAP => backend(true),
        KERNEL_USER_ARRAY => backend(false),
        #[cfg(test)]
        EXTENSION if EXT_SLOT.0.load(Acquire) == plan.ty => EXT_SLOT.1.get(),
        _ => None,
    }
}
pub(crate) fn create(header: &segment::Mapped, hdr: &mut Handler, fd: i32) -> Result<(), i32> {
    if hdr.id >= 0 {
        let (old, slab) = unsafe { header.entry(hdr.id) }.ok_or(-sys::EBADF)?;
        (hdr.attr, hdr.name, hdr.ty) = (old.attr, old.name, old.ty);
        // A descriptor move must retain the original GPU allocation and IPC
        // handle. Only external descriptor-backed maps need a new binding.
        let keep = !matches!(slab.plan.backend, EXTENSION | KERNEL_USER_ARRAY)
            && slab.plan.ty != GPU_KERNEL_SHARED_ARRAY_MAP;
        if keep {
            slab.retain();
            (hdr.offset, hdr.len) = (old.offset, old.len);
            return Ok(());
        }
    } else {
        hdr.id = 0;
    }
    let (page, plan) = (header.page, plan(hdr.attr, header.page, fd)?);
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
        let mem = header.offset(off);
        let raw = unsafe { &mut *mem.cast::<Slab>() };
        (raw.refs, raw.offset, raw.locks) = (1.into(), offset, locks);
        raw.plan = MapPlan { bytes, ..plan };
        (plan.backend == BLOOM_FILTER && hdr.attr.flags & 64 == 0)
            .then(|| raw.seed = sys::bloom_seed());
        // End the exclusive header borrow before projecting the trailing locks.
        let view = unsafe { View::<Slab>::from_region(mem, len, 0) }.ok_or(oom)?;
        if view.locks().iter().any(|lock| !unsafe { lock.init() }) {
            view.discard();
            return Err(oom);
        }
        (hdr.offset, hdr.len) = (off, len);
        Ok(slab.insert(view).data())
    };
    // Size and initialize each private reservation together, before publication.
    let rc = match plan.backend {
        HASH => return unsafe { hash::create(&plan, reserve) },
        LPM_TRIE => return unsafe { Trie::create(&plan, reserve) },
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
            let data = reserve(plan.bytes)?;
            matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY)
                .then(|| unsafe { data.write_bytes(255, plan.bytes) });
            0
        }
    };
    let view = slab.ok_or(if rc < 0 { rc } else { oom })?;
    return_if!(rc >= 0, Ok(()));
    view.discard();
    Err(rc)
}
fn release_ref(refs: &AtomicU32, destroy: impl FnOnce()) {
    (refs.fetch_sub(1, AcqRel) == 1).then(destroy);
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
    let dst = sys::task::scratch();
    return_if!(dst.is_null(), fail(err, -sys::ENOSPC));
    unsafe { dst.write_unaligned(fd) };
    dst.cast()
}
#[cfg(all(test, target_os = "linux"))]
#[inline(always)]
pub(crate) unsafe fn map_slab(fd: i32) -> Option<View<'static, Slab>> {
    unsafe { segment::mapped()?.entry(fd) }.map(|(_, slab)| slab)
}
// Project metadata while the descriptor is live. No borrow of the slab escapes.
#[inline(always)]
pub(crate) fn with_slab<T>(fd: i32, read: impl FnOnce(View<'_, Slab>) -> T) -> Option<T> {
    unsafe { segment::mapped()?.entry(fd) }.map(|(_, slab)| read(slab))
}
impl<'a> View<'a, Slab> {
    fn map_ref(&self, fd: i32) -> MapRef<'a> {
        MapRef {
            fd,
            ty: self.plan.ty,
            storage: self.bytes().0,
        }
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
        let ok = matches!(ty, PROG_ARRAY | PERF_EVENT_ARRAY | ARRAY_OF_MAPS);
        return_if!(
            !ok || self.plan.ty != ty || self.plan.bytes != count * 4,
            None
        );
        // Descriptor arrays store aligned 32-bit entries.
        unsafe { self.slice(self.offset, count) }
    }
    unsafe fn backend(&self, fd: i32, op: u32, key: Key, val: Data, fl: u64) -> Result<Data, i64> {
        let imp = map_backend(&self.plan).ok_or(-EOPNOTSUPP)?;
        let map = self.map_ref(fd);
        let (key_len, val_len) = imp.sizes(map, self.plan.key, self.plan.size);
        let bytes = |ptr: Key, len| (!ptr.is_null()).then(|| unsafe { from_raw_parts(ptr, len) });
        let map_op = match op {
            0 => MapOp::Lookup,
            1 => MapOp::Update(bytes(val, val_len), fl),
            4 if !val.is_null() => MapOp::NextKey(unsafe { from_raw_parts_mut(val, key_len) }),
            4 => MapOp::NextKey(&mut []),
            _ => MapOp::Delete,
        };
        imp.access(map, bytes(key, key_len), map_op)
            .map(|out| out.as_ptr().cast_mut().cast())
    }
    fn apply_safe<'b>(
        &self,
        (fam, op, fl, sys): (i32, u32, u64, bool),
        inp: impl Fn(bool, usize) -> Option<Input<'b>>,
        out: impl Fn(usize) -> Option<ShmSlice<'b>>,
    ) -> i64 {
        let plan = &self.plan;
        let id = |use_val| Some(u32::from_ne_bytes(*inp(use_val, 4)?.word().first_chunk()?));
        match fam {
            ARRAY | STACK_TRACE if op == 4 => array::next_key(self, id(false), out(4)),
            ARRAY if matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY) => {
                array::fd_store(self, id(false), op == 1, id(true))
            }
            ARRAY if op == 1 => {
                let width = plan.width(if sys { plan.ncpu } else { 0 });
                plan.update(self.bytes(), id(false), inp(true, width), fl, sys)
            }
            ARRAY => -EINVAL,
            HASH => {
                let this = some_or_return!(unsafe { self.payload::<hash::Map>() }, -EINVAL);
                return_if!(!this.slots_valid(), -EINVAL);
                let key_len = this.key_size as usize;
                if op == 4 {
                    let dst = some_or_return!(out(key_len), -EINVAL);
                    return this.next_key(inp(false, key_len), dst) as i64;
                }
                let (upd, all) = (op == 1, sys || op != 1);
                let low = fl as u32 as u64;
                let masked = if plan.slots == 0 { fl } else { low };
                // Private vCPU slots never cross the syscall boundary.
                let off = status!(plan.slot_offset(0, if all { -1 } else { i32::MIN }));
                let width = plan.width(if all { plan.ncpu } else { 0 });
                let key = some_or_return!(inp(false, key_len), if upd { -EINVAL } else { -ENOENT });
                let bad = upd && masked > 2 || off + width > this.value_size as usize;
                return_if!(bad, -EINVAL);
                let change = if upd {
                    Ok((some_or_return!(inp(true, width), -EINVAL), masked))
                } else {
                    Err(out(width))
                };
                this.mutate(self.locks(), key, change, (off, width), sys)
            }
            STACK_TRACE => id(false).map_or(-EINVAL, |idx| {
                hash::remove_row(self, idx, out(plan.size as usize))
            }),
            BLOOM_FILTER => {
                let val = some_or_return!(inp(true, plan.size as usize), -EINVAL);
                let (bits, nr_hashes, seed) = (self.bytes(), plan.hashes.into(), self.seed);
                let filter = BloomFilter {
                    bits,
                    nr_hashes,
                    seed,
                    algo: 1,
                };
                filter.apply(val, (op != 6).then_some(fl))
            }
            _ => -EOPNOTSUPP,
        }
    }
    #[inline(always)]
    unsafe fn lookup_in(&self, fd: i32, key: Key, cpu: i32, err: &mut i32) -> Data {
        let (plan, sys) = (&self.plan, cpu == -1);
        let read_id = || (!key.is_null()).then(|| unsafe { read_key(key) });
        match plan.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => {
                let idx = read_id().unwrap_or(u32::MAX);
                plan.lookup(self.bytes(), self.descriptors(plan.ty), idx, cpu, err)
            }
            Ok(HASH) => {
                let local = !sys && plan.slots != 0;
                return_if!(local && key.is_null(), fail(err, -ENOENT));
                let off = some_or_return!(plan.slot_offset(0, cpu).ok(), fail(err, -EINVAL));
                let mark = !sys || plan.slots == 0;
                let base = unsafe { hash::lookup(self.payload(), key, Data::default(), mark) };
                return_if!(local && base.is_null(), fail(err, -ENOENT));
                base.wrapping_add(off)
            }
            Ok(HASH_OF_MAPS) => {
                let mut inner = 0i32;
                let out = core::ptr::from_mut(&mut inner).cast();
                let hit = unsafe { hash::lookup(self.payload(), key, out, false) };
                return_if!(hit.is_null() || inner == 0, Data::default());
                return_if!(!sys, inner as usize as Data);
                descriptor(inner, &mut 0)
            }
            Ok(LPM_TRIE) => {
                let trie = some_or_return!(unsafe { Trie::at(self) }, fail(err, -EINVAL));
                unsafe { trie.lookup(key, err) }
            }
            Ok(QUEUE) => unsafe { self.queue(Data::default(), 0, 0) }.unwrap_or_default(),
            Ok(STACK_TRACE) => {
                read_id().map_or(Data::default(), |idx| hash::lookup_row(self, idx).cast())
            }
            Ok(KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION) => {
                match unsafe { self.backend(fd, 0, key, Data::default(), 0) } {
                    Ok(ptr) => ptr,
                    Err(rc) if plan.backend == EXTENSION => fail(err, rc),
                    Err(_) => Data::default(),
                }
            }
            _ => fail(err, -EOPNOTSUPP),
        }
    }
}
/// # Safety
/// `key` must be valid for the map's key size (or null when the map type allows it).
#[inline(always)]
pub unsafe fn map_lookup(fd: i32, key: Key, cpu: i32, err: &mut i32) -> Data {
    with_slab(fd, |slab| unsafe { slab.lookup_in(fd, key, cpu, err) }).unwrap_or_default()
}
/// # Safety
/// `key` and `val` must be valid for the map's key/value layout for the requested `op`.
#[inline(always)]
pub unsafe fn map_apply(id: i32, op: u32, key: Key, val: Data, fl: u64, sys: bool) -> i64 {
    let inp = |use_val, len| {
        let ptr = if use_val { val.cast_const() } else { key };
        (!ptr.is_null()).then(|| unsafe { Input::new(ptr, len) })
    };
    let out = |len| (!val.is_null()).then(|| unsafe { ShmSlice::new(val, len) });
    with_slab(id, |slab| {
        match status!(slab.plan.route(op, sys, !val.is_null())) {
            LPM_TRIE => unsafe {
                let trie = some_or_return!(Trie::at(&slab), -EINVAL);
                return_if!(op == 4 && val.is_null(), -EINVAL);
                return_if!(op == 4 && !key.is_null(), -ENOENT);
                return_if!(op == 4, trie.first_key(val) as i64);
                let _guard = status!(slab.writer());
                trie.change(key, val, (op == 1).then_some(fl))
            },
            QUEUE => unsafe { slab.queue(val, op, fl) }.err().unwrap_or(0),
            KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION => {
                unsafe { slab.backend(id, op, key, val, fl) }.map_or_else(|rc| rc, |_| 0)
            }
            fam => slab.apply_safe((fam, op, fl, sys), inp, out),
        }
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
    let (hdr, slab) = unsafe { segment::mapped().and_then(|seg| seg.entry(fd)) }.ok_or(MISSING)?;
    let plan = slab.plan;
    if let Some(dev) = backend(true).filter(|_| plan.backend == DEVICE_MAP && plan.bytes != 0) {
        let size = dev.sizes(slab.map_ref(fd), plan.key, plan.size).1;
        return u32::try_from(size).map_err(|_| INVALID);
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
    with_slab(fd, |slab| {
        let mut err = 0;
        let src = unsafe { slab.lookup_in(fd, key, -1, &mut err) };
        return_if!(src.is_null(), if err < 0 { err } else { MISSING });
        return_if!(out.is_null(), -EFAULT as i32);
        let (src_sl, dst_sl) = unsafe { (ShmSlice::new(src, len), ShmSlice::new(out, len)) };
        if slab.plan.ty != PERCPU_ARRAY {
            dst_sl.copy(src_sl.input());
            return 0;
        }
        return_if!(len != slab.plan.width(slab.plan.ncpu), INVALID);
        slab.plan.copy_value(true, src_sl.input(), dst_sl);
        0
    })
    .unwrap_or(MISSING)
}
// Lock-free stack traces over caller-owned storage with aligned frame slices.
pub(crate) fn hash_frames(frames: &[u64]) -> u64 {
    let mix = |seed: u64, val: u64| {
        let mixed = val.wrapping_add(0x9e3779b97f4a7c15);
        seed ^ mixed.wrapping_add(seed << 6).wrapping_add(seed >> 2)
    };
    frames
        .iter()
        .fold(mix(0, frames.len() as u64), |seed, &val| mix(seed, val))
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
