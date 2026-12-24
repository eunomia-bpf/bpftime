// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use crate::map::dispatch::{self, *};
use crate::{
    map::{array, hash, stack_trace, Data, Key},
    shm::{lock::ShmLock, segment},
    sys::{self, fail, Input, View, EFAULT, EINVAL, EOPNOTSUPP},
    *,
};
use core::sync::atomic::{Ordering::*, *};
use segment::{Slab, Trie};
use sys::{ENOENT, ENOMEM};
#[derive(Clone, Copy, Default)]
pub struct MapOps {
    pub alloc: Option<unsafe extern "C" fn(i32, Name, MapAttr) -> i32>,
    pub free: Option<unsafe extern "C" fn(i32)>,
    pub lookup: Option<unsafe extern "C" fn(i32, Key, bool) -> Data>,
    pub update: Option<unsafe extern "C" fn(i32, Key, Key, u64, bool) -> i64>,
    pub delete: Option<unsafe extern "C" fn(i32, Key, bool) -> i64>,
    pub next: Option<unsafe extern "C" fn(i32, Key, Data, bool) -> i32>,
}
/// Borrow the key and any value or output buffer only during element access.
/// Next accepts a null key, lookup returns a borrowed pointer into live storage.
pub enum DeviceOp {
    Lookup,
    Update(Key, u64),
    Delete,
    Next(Data),
}

/// Built-in device maps own their slab. Attach state lives through detach.
pub struct DeviceHooks {
    pub access: unsafe fn(i32, Key, DeviceOp) -> Result<Data, i32>,
    pub create: unsafe fn(i32, &mut MapAttr, &mut dyn FnMut(usize) -> Data) -> i32,
    pub destroy: unsafe fn(Data),
    pub before_unmap: unsafe fn(Data),
    pub types: &'static [i32],
    pub owns: fn(crate::Ptr) -> bool,
    pub attach:
        unsafe fn(&core::cell::Cell<crate::Ptr>, crate::Ptr, crate::Ptr, &ProgState, i32) -> i32,
    pub release: unsafe fn(crate::Ptr),
}

// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [Option<MapOps>; MAP_TYPE_MAX as usize] = [None; MAP_TYPE_MAX as usize];
#[cfg(test)]
pub(crate) unsafe fn register_map_ops(ty: i32, ops: MapOps) -> i32 {
    return_if!(!(0..MAP_TYPE_MAX).contains(&ty), -1);
    unsafe { OPS[ty as usize] = Some(ops) };
    0
}
fn ops(p: &MapPlan) -> Option<MapOps> {
    return_if!(p.backend != EXTENSION, None);
    return_if!(!(0..MAP_TYPE_MAX).contains(&p.ty), None);
    // SAFETY: registration excludes dispatch. Copy only a checked slot.
    unsafe { OPS[p.ty as usize] }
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
    let oom = -ENOMEM as i32;
    let unsupported = -EOPNOTSUPP as i32;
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
        DEVICE_MAP => {
            let hooks = device().ok_or(unsupported)?;
            let mut allocate = |n| reserve(n).unwrap_or_default();
            unsafe { (hooks.create)(fd, &mut h.attr, &mut allocate) }
        }
        KERNEL_USER_ARRAY => {
            let k = kernel().ok_or(unsupported)?;
            let data = reserve(unsafe { (k.size)(a) })?;
            unsafe { (k.init)(fd, a, data.cast()) };
            0
        }
        EXTENSION if !header.config().allow_non_buildin_map_types => return Err(unsupported),
        EXTENSION => {
            reserve(0)?;
            let alloc = ops(&plan).and_then(|o| o.alloc);
            alloc.map_or(0, |f| unsafe { f(fd, h.name.as_ptr(), a) })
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
pub(crate) unsafe fn release_map(m: View<'_, Slab>) {
    // The final reference exclusively owns the backend allocation and its locks.
    release_ref(&m.refs, || unsafe {
        if m.plan.backend == KERNEL_USER_ARRAY {
            kernel().map_or((), |k| (k.drop)(m.plan.ty, m.data().cast()))
        } else if m.plan.backend == DEVICE_MAP && m.plan.bytes != 0 {
            // Descriptors and links share the same view until the last release.
            device().map_or((), |d| (d.destroy)(m.data()))
        } else if let Some(free) = ops(&m.plan).and_then(|o| o.free) {
            free(m.plan.id)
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
            Ok(KERNEL_USER_ARRAY) => kernel().map_or(null_mut(), |o| unsafe {
                (o.lookup)(p.ty, self.data().cast(), k)
            }),
            Ok(DEVICE_MAP) => device()
                .and_then(|d| unsafe { (d.access)(id, k, DeviceOp::Lookup) }.ok())
                .unwrap_or_default(),
            Ok(EXTENSION) => match ops(p).and_then(|o| o.lookup) {
                Some(f) => unsafe { f(id, k, sys) },
                None => fail(err, -EOPNOTSUPP),
            },
            _ => fail(err, -EOPNOTSUPP),
        }
    }
}
/// Project the validated payload extent together with the type that selected it.
/// The caller keeps the descriptor live while accessing the returned storage.
pub fn device_storage(fd: i32) -> Option<(i32, Data, usize)> {
    let (h, m) = unsafe { segment::mapped()?.entry(fd) }?;
    return_if!(h.attr.ty != h.ty, None);
    (m.plan.backend == DEVICE_MAP && m.plan.ty == h.ty && dispatch::is_gpu(h.ty))
        .then(|| (h.ty, m.data(), m.plan.bytes))
}
pub fn bpftime_map_storage(fd: i32) -> Data {
    slab_fields(fd, |m| match m.plan.backend {
        DEVICE_MAP if m.plan.bytes == 0 => null_mut(),
        _ => m.data(),
    })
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
    let p = m.plan;
    dispatch::value_size(p.ty, p.size, p.ncpu, h.attr.gpu_thread_count)
}
pub(crate) fn array_data(fd: i32) -> Data {
    slab_fields(fd, |m| match m.plan.backend {
        ARRAY if m.plan.bytes != 0 => m.data(),
        _ => null_mut(),
    })
}
#[inline(always)]
pub(crate) unsafe fn lookup(fd: i32, k: Key, sys: bool) -> Key {
    let cpu = if sys { -1 } else { i32::MIN };
    let m = some_or_return!(unsafe { map_slab(fd) }, null_mut());
    unsafe { m.lookup(fd, k, cpu, &mut 0) }
}
#[inline(always)]
pub(crate) unsafe fn apply(id: i32, op: u32, k: Key, v: Data, f: u64, sys: bool) -> i64 {
    let m = some_or_return!(unsafe { map_slab(id) }, -ENOENT);
    let p = &m.plan;
    let d = m.data();
    match status!(p.route(op, sys, !v.is_null())) {
        ARRAY | STACK_TRACE if op == 4 => unsafe { array::next_key(&m, k, v) },
        ARRAY if matches!(p.ty, PERF_EVENT_ARRAY | PROG_ARRAY) => unsafe {
            p.fd_store(m.bytes(), k, (op == 1).then_some(v))
        },
        ARRAY if op == 1 => unsafe { p.update(m.bytes(), k, v, f, sys) },
        ARRAY => -EINVAL,
        HASH => unsafe {
            return_if!(op == 4, hash::next_key(&m, k, v) as i64);
            hash::mutate(&m, k, v, (op == 1).then_some(f), sys)
        },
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
        STACK_TRACE => unsafe {
            return_if!(k.is_null(), -EINVAL);
            stack_trace::remove(&m, sys::read_key(k), v.cast())
        },
        QUEUE => unsafe { m.queue(v, op, f) }.err().unwrap_or(0),
        BLOOM_FILTER => {
            return_if!(v.is_null(), -EINVAL);
            let filter = BloomFilter {
                bits: m.bytes(),
                nr_hashes: p.hashes.into(),
                seed: m.seed,
                algo: 1,
            };
            let value = unsafe { Input::new(v, p.size as usize) };
            filter.apply(value, (op != 6).then_some(f))
        }
        KERNEL_USER_ARRAY => unsafe {
            let o = some_or_return!(kernel(), -EOPNOTSUPP);
            match op {
                1 => (o.update)(p.ty, d.cast(), k, v, f),
                4 => (o.next)(p.ty, d.cast(), k, v).into(),
                _ => (o.delete)(p.ty, d.cast(), k),
            }
        },
        DEVICE_MAP => {
            let hooks = some_or_return!(device(), -EOPNOTSUPP);
            let op = match op {
                1 => DeviceOp::Update(v, f),
                4 => DeviceOp::Next(v),
                _ => DeviceOp::Delete,
            };
            unsafe { (hooks.access)(id, k, op) }.map_or_else(i64::from, |_| 0)
        }
        EXTENSION => unsafe {
            let ops = some_or_return!(ops(p), -EOPNOTSUPP);
            match op {
                1 => ops.update.map(|fun| fun(id, k, v, f, sys)),
                4 => ops.next.map(|fun| fun(id, k, v, sys).into()),
                _ => ops.delete.map(|fun| fun(id, k, sys)),
            }
            .unwrap_or(-EOPNOTSUPP)
        },
        _ => -EOPNOTSUPP,
    }
}
pub fn bpftime_map_refs(fd: i32) -> u32 {
    slab_fields(fd, |m| m.refs.load(Acquire))
}
pub unsafe fn bpftime_map_lookup(fd: i32, k: Key, err: &mut i32) -> Key {
    let m = some_or_return!(unsafe { map_slab(fd) }, fail(err, -sys::ENOENT));
    unsafe { m.lookup(fd, k, -1, err) }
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
static DEVICE: AtomicPtr<DeviceHooks> = AtomicPtr::new(null_mut());
/// Returns false if another table already owns device state.
///
/// # Safety
/// Callbacks must remain valid for the process lifetime. Each opaque allocation
/// must be consumed only by its matching destroy or release callback.
pub unsafe fn install_device_hooks(hooks: &'static DeviceHooks) -> bool {
    let ptr = core::ptr::from_ref(hooks).cast_mut();
    // Repeated polls only need a load once the backend is registered.
    let current = DEVICE.load(Acquire);
    return_if!(!current.is_null(), current == ptr);
    let installed = DEVICE.compare_exchange(current, ptr, Release, Acquire);
    installed.err().is_none_or(|p| p == ptr)
}
pub(crate) fn device() -> Option<&'static DeviceHooks> {
    // The first static table stays installed through context teardown.
    unsafe { DEVICE.load(Acquire).as_ref() }
}
static KERNEL: AtomicPtr<KernelHooks> = AtomicPtr::new(null_mut());
pub fn install_kernel_hooks(hooks: &'static KernelHooks) {
    KERNEL.store(core::ptr::from_ref(hooks).cast_mut(), Release)
}
pub struct KernelHooks {
    pub size: unsafe fn(MapAttr) -> usize,
    pub init: unsafe fn(i32, MapAttr, crate::Ptr),
    pub drop: unsafe fn(i32, crate::Ptr),
    pub lookup: unsafe fn(i32, crate::Ptr, Key) -> Data,
    pub update: unsafe fn(i32, crate::Ptr, Key, Key, u64) -> i64,
    pub delete: unsafe fn(i32, crate::Ptr, Key) -> i64,
    pub next: unsafe fn(i32, crate::Ptr, Key, Data) -> i32,
    pub output: unsafe fn(crate::Ptr, Key, usize) -> i64,
    pub run: unsafe fn(i32, crate::Ptr, usize, *mut u64) -> i64,
    pub after_fork: unsafe fn(),
}
pub(crate) fn kernel() -> Option<&'static KernelHooks> {
    // Only install_kernel_hooks publishes a static reference.
    unsafe { KERNEL.load(Acquire).as_ref() }
}
pub unsafe fn bpftime_shared_perf_event_output(fd: i32, data: Key, len: usize) -> i32 {
    let slab = some_or_return!(unsafe { map_slab(fd) }, INVALID);
    return_if!(slab.plan.ty != 1004, INVALID);
    let hooks = some_or_return!(kernel(), -sys::ENOTSUP as i32);
    unsafe { (hooks.output)(slab.data().cast(), data, len) as i32 }
}
