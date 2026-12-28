// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use crate::map::dispatch::{self, *};
use crate::{
    map::{array, hash, stack_trace, Data, Key},
    shm::{lock::ShmLock, segment},
    sys::{self, fail, Input, ShmSlice, View, EFAULT, EINVAL, EOPNOTSUPP},
    *,
};
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{Ordering::*, *};
use segment::{Slab, Trie};
use sys::{ENOENT, ENOMEM};
#[derive(Clone, Copy)]
pub struct MapRef<'a> {
    pub fd: i32,
    pub ty: i32,
    pub storage: &'a [AtomicU8],
}
pub type Alloc<'a> = dyn FnMut(usize) -> Option<&'a mut [u8]> + 'a;
pub type MapResult<'a> = Result<&'a [AtomicU8], i64>;
/// Element operation routed to a `MapBackend`.
pub enum MapOp<'a> {
    Lookup,
    Update(Option<&'a [u8]>, u64),
    Delete,
    NextKey(&'a mut [u8]),
}
/// Safe backend interface for built-in device, kernel-shared, and external maps.
/// Backends own their slab payload layout and stay installed through context teardown.
pub trait MapBackend: Sync {
    fn create<'a>(&self, _fd: i32, _attr: &MapAttr, _alloc: &mut Alloc<'a>) -> i32 {
        0
    }
    fn destroy(&self, _map: MapRef<'_>) {}
    fn access<'a>(&self, _map: MapRef<'a>, _key: Option<&[u8]>, _op: MapOp<'_>) -> MapResult<'a> {
        Err(-EOPNOTSUPP)
    }
    fn sizes(&self, _map: MapRef<'_>, key: u32, value: u32) -> (usize, usize) {
        (key as usize, value as usize)
    }
    fn before_unmap(&self) {}
    fn output(&self, _storage: &[AtomicU8], _data: &[u8]) -> i32 {
        -sys::ENOTSUP as i32
    }
    fn run_prog(&self, _fd: i32, _ctx: &[u8]) -> Result<u64, i32> {
        Err(-sys::ENOTSUP as i32)
    }
    fn after_fork(&self) {}
}

struct Slot(AtomicU32, Bss<Option<&'static dyn MapBackend>>);
impl Slot {
    fn install(&self, be: &'static dyn MapBackend) -> bool {
        let set = || (unsafe { *self.1 .0.get() = Some(be) }, true).1;
        init_once(&self.0, || false, set);
        self.get().is_some_and(|cur| core::ptr::addr_eq(cur, be))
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
pub fn register_map_backend(device: bool, backend: &'static dyn MapBackend) -> bool {
    BACKENDS[usize::from(device)].install(backend)
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn register_extension_backend(map_type: i32, backend: &'static dyn MapBackend) {
    EXT_SLOT.1 .0.store(0, Release);
    EXT_SLOT.0.store(map_type, Release);
    EXT_SLOT.1.install(backend);
}
pub(crate) fn backend(device: bool) -> Option<&'static dyn MapBackend> {
    BACKENDS[usize::from(device)].get()
}
pub fn shared_perf_event_output(fd: i32, data: &[u8]) -> i32 {
    let hit = unsafe { map_slab(fd) }.filter(|item| item.plan.ty == 1004);
    let slab = some_or_return!(hit, INVALID);
    backend(false).map_or(-sys::ENOTSUP as i32, |be| be.output(slab.bytes().0, data))
}
fn map_backend(plan: &MapPlan) -> Option<&'static dyn MapBackend> {
    match plan.backend {
        DEVICE_MAP => backend(true),
        KERNEL_USER_ARRAY => backend(false),
        EXTENSION => {
            #[cfg(test)]
            if EXT_SLOT.0.load(Acquire) == plan.ty {
                return EXT_SLOT.1.get();
            }
            None
        }
        _ => None,
    }
}
pub(super) fn create(header: &segment::Mapped, h: &mut Handler, fd: i32) -> Result<(), i32> {
    if h.id < 0 {
        h.id = 0;
    } else {
        let (old, slab) = unsafe { header.entry(h.id) }.ok_or(-sys::EBADF)?;
        (h.attr, h.name, h.ty) = (old.attr, old.name, old.ty);
        // A descriptor move must retain the original GPU allocation and IPC
        // handle. Only external descriptor-backed maps need a new binding.
        if !matches!(slab.plan.backend, EXTENSION | KERNEL_USER_ARRAY)
            && slab.plan.ty != GPU_KERNEL_SHARED_ARRAY_MAP
        {
            slab.retain();
            (h.offset, h.len) = (old.offset, old.len);
            return Ok(());
        }
    }
    let (a, page) = (h.attr, header.page);
    let plan = dispatch::plan(a, page, fd)?;
    // A backend may retry a smaller allocation until one reservation succeeds.
    let locks = match plan.backend {
        HASH => hash::STRIPES,
        LPM_TRIE | QUEUE | DEVICE_MAP => 1,
        _ => 0,
    };
    let align = if plan.backend == RINGBUF { page } else { 8 };
    let offset =
        sys::align_up(size_of::<Slab>() + locks * size_of::<ShmLock>(), align).ok_or(INVALID)?;
    let mut slab = None;
    let (oom, unsupported) = (-ENOMEM as i32, -EOPNOTSUPP as i32);
    let mut reserve = |bytes| {
        return_if!(slab.is_some(), Err(oom));
        let len = offset.checked_add(bytes).ok_or(oom)?;
        let off = header.allocate(len, page).ok_or(oom)?;
        let mem = header.offset(off);
        let m = unsafe { &mut *mem.cast::<Slab>() };
        (m.refs, m.offset, m.locks) = (1.into(), offset, locks);
        m.plan = MapPlan { bytes, ..plan };
        if plan.backend == BLOOM_FILTER && a.flags & 64 == 0 {
            m.seed = sys::bloom_seed();
        }
        // End the exclusive header borrow before projecting the trailing locks.
        let m = unsafe { View::<Slab>::from_region(mem, len, 0) }.ok_or(oom)?;
        for lock in m.locks() {
            if !unsafe { lock.init() } {
                m.discard();
                return Err(oom);
            }
        }
        (h.offset, h.len) = (off, len);
        Ok(slab.insert(m).data())
    };
    // Size and initialize each private reservation together, before publication.
    let rc = match plan.backend {
        HASH => return unsafe { hash::create(&plan, reserve) },
        LPM_TRIE => return unsafe { Trie::create(&plan, reserve) },
        DEVICE_MAP | KERNEL_USER_ARRAY => {
            let backend = map_backend(&plan).ok_or(unsupported)?;
            let mut alloc = |bytes| {
                return_if!(bytes > isize::MAX as usize, None);
                // Exclusive private reservation before publication.
                Some(unsafe { from_raw_parts_mut(reserve(bytes).ok()?, bytes) })
            };
            backend.create(fd, &h.attr, &mut alloc)
        }
        EXTENSION if !header.config().allow_non_buildin_map_types => return Err(unsupported),
        EXTENSION => {
            reserve(0)?;
            map_backend(&plan).map_or(0, |be| be.create(fd, &h.attr, &mut |_| None))
        }
        _ => {
            let data = reserve(plan.bytes)?;
            if matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY) {
                unsafe { data.write_bytes(255, plan.bytes) };
            }
            0
        }
    };
    let m = slab.ok_or(if rc < 0 { rc } else { oom })?;
    return_if!(rc >= 0, Ok(()));
    m.discard();
    Err(rc)
}
fn release_ref(refs: &AtomicU32, destroy: impl FnOnce()) {
    if refs.fetch_sub(1, AcqRel) == 1 {
        destroy()
    }
}
pub(crate) fn release_map(m: View<'_, Slab>) {
    // The final reference exclusively owns the backend allocation and its locks.
    release_ref(&m.refs, || {
        let valid = m.plan.backend != DEVICE_MAP || m.plan.bytes != 0;
        if let Some(backend) = valid.then(|| map_backend(&m.plan)).flatten() {
            // Descriptors and links share the same view until the last release.
            backend.destroy(m.map_ref(m.plan.id));
        }
        m.discard();
    });
}
#[test]
fn duplicate_and_link_hold_the_gpu_view_until_final_release() {
    let refs = AtomicU32::new(3);
    let mut releases = 0;
    // Original descriptor, duplicate, then the retained link.
    for expected in [0, 0, 1] {
        release_ref(&refs, || releases += 1);
        assert_eq!(releases, expected);
    }
}
#[inline(always)]
pub(crate) unsafe fn map_slab(fd: i32) -> Option<View<'static, Slab>> {
    unsafe { segment::mapped()?.entry(fd) }.map(|(_, m)| m)
}

// Project metadata while the descriptor is live. No borrow of the slab escapes.
#[inline(always)]
fn slab_fields<T: Default>(fd: i32, read: impl FnOnce(View<'_, Slab>) -> T) -> T {
    unsafe { map_slab(fd) }.map(read).unwrap_or_default()
}
impl<'a> View<'a, Slab> {
    fn map_ref(&self, fd: i32) -> MapRef<'a> {
        let (ty, storage) = (self.plan.ty, self.bytes().0);
        MapRef { fd, ty, storage }
    }
    unsafe fn backend(&self, fd: i32, op: u32, key: Key, val: Data, fl: u64) -> Result<Data, i64> {
        let be = map_backend(&self.plan).ok_or(-EOPNOTSUPP)?;
        let map = self.map_ref(fd);
        let (klen, vlen) = be.sizes(map, self.plan.key, self.plan.size);
        let bytes = |ptr: Key, len| (!ptr.is_null()).then(|| unsafe { from_raw_parts(ptr, len) });
        let map_op = match op {
            0 => MapOp::Lookup,
            1 => MapOp::Update(bytes(val, vlen), fl),
            4 if !val.is_null() => MapOp::NextKey(unsafe { from_raw_parts_mut(val, klen) }),
            4 => MapOp::NextKey(&mut []),
            _ => MapOp::Delete,
        };
        Ok(be
            .access(map, bytes(key, klen), map_op)?
            .as_ptr()
            .cast_mut()
            .cast())
    }
    fn discard(&self) {
        // destroy skips uninitialized locks on partial allocation failure.
        for lock in self.locks() {
            unsafe { lock.destroy() };
        }
        segment::deallocate(self.offset(0));
    }
    pub(crate) fn descriptors(&self, ty: i32) -> Option<&'a [AtomicI32]> {
        let n = self.plan.entries as usize;
        return_if!(!matches!(ty, PROG_ARRAY | PERF_EVENT_ARRAY), None);
        return_if!(self.plan.ty != ty || self.plan.bytes != n * 4, None);
        // Both descriptor arrays store aligned 32-bit entries.
        unsafe { self.slice(self.offset, n) }
    }
    #[inline(always)]
    pub(crate) unsafe fn lookup(&self, id: i32, k: Key, cpu: i32, err: &mut i32) -> Data {
        let p = &self.plan;
        let sys = cpu == -1;
        match p.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => unsafe { p.array_lookup(self.bytes(), k, cpu, err) },
            Ok(HASH) => {
                let local = !sys && p.slots != 0;
                return_if!(local && k.is_null(), fail(err, -ENOENT));
                let off = some_or_return!(p.slot_offset(0, cpu).ok(), fail(err, -EINVAL));
                let mark = !sys || p.slots == 0;
                let base = unsafe { hash::lookup(self.payload(), k, null_mut(), mark) };
                return_if!(local && base.is_null(), fail(err, -ENOENT));
                base.wrapping_add(off)
            }
            Ok(HASH_OF_MAPS) => unsafe {
                let mut inner = 0i32;
                let hit = hash::lookup(self.payload(), k, (&raw mut inner).cast(), false);
                return_if!(hit.is_null() || inner == 0, null_mut());
                return_if!(!sys, inner as usize as Data);
                array::descriptor(inner, &mut 0)
            },
            Ok(LPM_TRIE) => unsafe {
                let h = some_or_return!(Trie::at(self), fail(err, -EINVAL));
                h.lookup(k, err)
            },
            Ok(QUEUE) => unsafe { self.queue(null_mut(), 0, 0) }.unwrap_or_default(),
            Ok(STACK_TRACE) if !k.is_null() => {
                stack_trace::lookup(self, unsafe { sys::read_key(k) }).cast()
            }
            Ok(KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION) => unsafe {
                self.backend(id, 0, k, null_mut(), 0)
            }
            .unwrap_or_else(|rc| [null_mut(), fail(err, rc)][usize::from(p.backend == EXTENSION)]),
            _ => fail(err, -EOPNOTSUPP),
        }
    }
}
pub fn bpftime_map_storage(fd: i32) -> Data {
    with_map_storage(fd, |map_ref| map_ref.storage.as_ptr().cast_mut().cast()).unwrap_or_default()
}
pub fn with_map_storage<T>(fd: i32, read: impl FnOnce(MapRef<'_>) -> T) -> Option<T> {
    unsafe { map_slab(fd) }
        .filter(|slab| slab.plan.backend != DEVICE_MAP || slab.plan.bytes != 0)
        .map(|slab| read(slab.map_ref(fd)))
}
pub fn with_map_lock<T>(fd: i32, index: usize, use_lock: impl FnOnce(&ShmLock) -> T) -> Option<T> {
    slab_fields(fd, |m| m.locks().get(index).map(use_lock))
}
pub(crate) use hash::StackTraceMap;
pub(crate) unsafe fn stack_map(fd: i32) -> Option<StackTraceMap<'static>> {
    unsafe { map_slab(fd) }.filter(|m| m.plan.ty == STACK_TRACE)
}
#[inline(always)]
pub fn ring_view(fd: i32) -> RingView {
    slab_fields(fd, |m| {
        let page = (m.plan.bytes / 2).saturating_sub(m.plan.entries as usize);
        let min = 8 + size_of::<shm::ring::Claims>();
        let valid = m.plan.ty == RINGBUF && page >= min && page & 7 == 0;
        return_if!(!valid, RingView::default());
        let p = m.data();
        RingView {
            data: p.wrapping_add(2 * page),
            tail: p.cast(),
            head: p.wrapping_add(page).cast(),
            cap: m.plan.entries,
        }
    })
}
pub fn map_value_size(fd: i32) -> Result<u32, i32> {
    let (h, m) = unsafe { segment::mapped().and_then(|s| s.entry(fd)) }.ok_or(MISSING)?;
    let plan = m.plan;
    if let Some(dev) = backend(true).filter(|_| plan.backend == DEVICE_MAP && plan.bytes != 0) {
        return u32::try_from(dev.sizes(m.map_ref(fd), plan.key, plan.size).1).map_err(|_| INVALID);
    }
    dispatch::value_size(plan.ty, plan.size, plan.ncpu, h.attr.gpu_thread_count)
}
pub(crate) fn array_data(fd: i32) -> Data {
    slab_fields(fd, |m| match m.plan.backend {
        ARRAY if m.plan.bytes != 0 => m.data(),
        _ => null_mut(),
    })
}
#[inline(always)]
pub(crate) unsafe fn lookup(fd: i32, k: Key, sys: bool) -> Key {
    let m = some_or_return!(unsafe { map_slab(fd) }, null_mut());
    unsafe { m.lookup(fd, k, if sys { -1 } else { i32::MIN }, &mut 0) }
}
#[inline(always)]
pub(crate) unsafe fn apply(id: i32, op: u32, k: Key, v: Data, f: u64, sys: bool) -> i64 {
    let m = some_or_return!(unsafe { map_slab(id) }, -ENOENT);
    let p = &m.plan;
    let input = |ptr: Key, n| (!ptr.is_null()).then(|| unsafe { Input::new(ptr, n) });
    let slice = |ptr: Data, n| (!ptr.is_null()).then(|| unsafe { ShmSlice::new(ptr, n) });
    match status!(p.route(op, sys, !v.is_null())) {
        ARRAY | STACK_TRACE if op == 4 => unsafe { array::next_key(&m, k, v) },
        ARRAY if matches!(p.ty, PERF_EVENT_ARRAY | PROG_ARRAY) => unsafe {
            p.fd_store(m.bytes(), k, (op == 1).then_some(v))
        },
        ARRAY if op == 1 => unsafe { p.update(m.bytes(), k, v, f, sys) },
        ARRAY => -EINVAL,
        HASH => {
            let this = some_or_return!(unsafe { m.payload::<hash::Map>() }, -EINVAL);
            return_if!(!this.slots_valid(), -EINVAL);
            let kn = this.key_size as usize;
            if op == 4 {
                return this.next_key(input(k, kn), some_or_return!(slice(v, kn), -EINVAL)) as i64;
            }
            let all = sys || op != 1;
            let fl = if p.slots != 0 { f as u32 as u64 } else { f };
            // Private vCPU slots never cross the syscall boundary.
            let off = status!(p.slot_offset(0, if all { -1 } else { i32::MIN }));
            let sz = p.width(if all { p.ncpu } else { 0 });
            let key = some_or_return!(input(k, kn), if op == 1 { -EINVAL } else { -ENOENT });
            let bad = op == 1 && fl > 2 || off + sz > this.value_size as usize;
            return_if!(bad, -EINVAL);
            let change = match op == 1 {
                true => Ok((some_or_return!(input(v, sz), -EINVAL), fl)),
                false => Err(slice(v, sz)),
            };
            this.mutate(m.locks(), key, change, (off, sz), sys)
        }
        LPM_TRIE => unsafe {
            let trie = some_or_return!(Trie::at(&m), -EINVAL);
            if op == 4 {
                return_if!(v.is_null(), -EINVAL);
                return_if!(!k.is_null(), -sys::ENOENT);
                return trie.first_key(v) as i64;
            }
            let _guard = status!(m.writer());
            trie.change(k, v, (op == 1).then_some(f))
        },
        STACK_TRACE => {
            return_if!(k.is_null(), -EINVAL);
            stack_trace::remove(&m, unsafe { sys::read_key(k) }, slice(v, p.size as usize))
        }
        QUEUE => unsafe { m.queue(v, op, f) }.err().unwrap_or(0),
        BLOOM_FILTER => {
            let value = some_or_return!(input(v, p.size as usize), -EINVAL);
            let filter = BloomFilter {
                bits: m.bytes(),
                nr_hashes: p.hashes.into(),
                seed: m.seed,
                algo: 1,
            };
            filter.apply(value, (op != 6).then_some(f))
        }
        KERNEL_USER_ARRAY | DEVICE_MAP | EXTENSION => {
            unsafe { m.backend(id, op, k, v, f) }.map_or_else(|code| code, |_| 0)
        }
        _ => -EOPNOTSUPP,
    }
}
pub fn bpftime_map_refs(fd: i32) -> u32 {
    slab_fields(fd, |m| m.refs.load(Acquire))
}

/// Copy a syscall result while matching the shared slot's atomic widths.
pub unsafe fn map_lookup_copy(fd: i32, k: Key, out: Data, len: usize) -> i32 {
    let m = some_or_return!(unsafe { map_slab(fd) }, MISSING);
    let mut err = 0;
    let src = unsafe { m.lookup(fd, k, -1, &mut err) };
    return_if!(src.is_null(), if err < 0 { err } else { MISSING });
    return_if!(out.is_null(), -EFAULT as i32);
    let p = &m.plan;
    let copy = |off, n| unsafe { sys::atomic_load_bytes(src.add(off), out.add(off), n) };
    match p.backend {
        ARRAY if p.ty == PERCPU_ARRAY => {
            return_if!(len != p.width(p.ncpu), INVALID);
            p.copy_parts(true, copy)
        }
        ARRAY | QUEUE | STACK_TRACE => copy(0, len),
        _ => unsafe { core::ptr::copy(src, out, len) },
    }
    0
}
