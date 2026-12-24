// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use crate::map::dispatch::{self, *};
use crate::{
    map::{array, bloom_filter, hash, stack_trace, Data, Key},
    shm::{lock::ShmLock, segment},
    sys::{self, fail, ShmSlice, View, EFAULT, EINVAL, EOPNOTSUPP},
    *,
};
use core::sync::atomic::{Ordering::*, *};
use segment::{Slab, Trie};
use sys::{E2BIG, ENOENT, ENOMEM};
#[derive(Clone, Copy, Default)]
pub struct MapOps {
    pub alloc: Option<unsafe extern "C" fn(i32, Name, MapAttr) -> i32>,
    pub free: Option<unsafe extern "C" fn(i32)>,
    pub lookup: Option<unsafe extern "C" fn(i32, Key, bool) -> Data>,
    pub update: Option<unsafe extern "C" fn(i32, Key, Key, u64, bool) -> i64>,
    pub delete: Option<unsafe extern "C" fn(i32, Key, bool) -> i64>,
    pub next: Option<unsafe extern "C" fn(i32, Key, Data, bool) -> i32>,
}
/// Built-in device maps own their slab and use only the element callbacks
/// of `maps`. The attach state lives until the context resets after detach.
pub struct DeviceHooks {
    pub maps: MapOps,
    pub create: unsafe fn(i32, &MapAttr, &mut dyn FnMut(usize) -> Data) -> i32,
    pub destroy: unsafe fn(Data),
    pub threads: unsafe fn(i32) -> u64,
    pub before_unmap: unsafe fn(Data),
    pub types: &'static [i32],
    pub owns: fn(crate::Ptr) -> bool,
    pub attach:
        unsafe fn(&core::cell::Cell<crate::Ptr>, crate::Ptr, crate::Ptr, &ProgState, i32) -> i32,
    pub release: unsafe fn(crate::Ptr),
}

// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [Option<MapOps>; MAP_TYPE_MAX as usize] = [None; MAP_TYPE_MAX as usize];
pub unsafe fn register_map_ops(ty: i32, ops: MapOps) -> i32 {
    return_if!(!(0..MAP_TYPE_MAX).contains(&ty), -1);
    unsafe { OPS[ty as usize] = Some(ops) };
    0
}
fn ops(p: &MapPlan) -> Option<MapOps> {
    return_if!(p.backend == DEVICE_MAP, device().map(|d| d.maps));
    return_if!(p.backend != EXTENSION, None);
    return_if!(!(0..MAP_TYPE_MAX).contains(&p.ty), None);
    // SAFETY: registration excludes dispatch. Copy only a checked slot.
    unsafe { OPS[p.ty as usize] }
}
pub(super) fn create(header: &segment::Mapped, h: &mut Handler, fd: i32) -> Result<(), i32> {
    if h.id < 0 {
        h.id = 0;
    } else {
        let old = header.handler(h.id, 1).ok_or(-sys::EBADF)?;
        let slab = unsafe { header.slab(old) }.ok_or(-sys::EBADF)?;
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
    let (size, n) = (a.value_size, a.max_ents as usize);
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
    let mut reserve = |bytes| {
        return_if!(slab.is_some(), Err(oom));
        let len = offset.checked_add(bytes).ok_or(oom)?;
        let mem = header.allocate(len, page).ok_or(oom)?;
        let m = unsafe { &mut *mem.cast::<Slab>() };
        (m.refs, m.offset, m.locks) = (1.into(), offset, locks);
        m.plan = MapPlan { bytes, ..plan };
        if plan.backend == BLOOM_FILTER && a.flags & 64 == 0 {
            m.seed = sys::bloom_seed();
        }
        // End the exclusive header borrow before projecting the trailing locks.
        let m = unsafe { View::<Slab>::from_region(mem, len, 0) }.ok_or(oom)?;
        let locks = m.locks();
        for (i, l) in locks.iter().enumerate() {
            if !unsafe { l.init() } {
                locks[..i].iter().for_each(|prev| unsafe { prev.destroy() });
                segment::deallocate(mem);
                return Err(oom);
            }
        }
        Ok(slab.insert(m).data())
    };
    // Size and initialize each private reservation together, before publication.
    let mut rc = 0;
    match plan.backend {
        HASH => unsafe { hash::create(&plan, reserve)? },
        ARRAY | QUEUE => {
            let bytes = n.checked_mul(plan.width()).ok_or(-E2BIG as i32)?;
            let data = reserve(bytes)?;
            if matches!(plan.ty, PERF_EVENT_ARRAY | PROG_ARRAY) {
                unsafe { data.write_bytes(255, bytes) };
            }
        }
        LPM_TRIE => {
            let (trie, bytes) = Trie::layout(&plan).ok_or(INVALID)?;
            unsafe { reserve(bytes)?.cast::<Trie>().write(trie) };
        }
        DEVICE_MAP => {
            let hooks = device().ok_or(-EOPNOTSUPP as i32)?;
            let mut allocate = |n| reserve(n).unwrap_or_default();
            rc = unsafe { (hooks.create)(fd, &a, &mut allocate) };
        }
        KERNEL_USER_ARRAY => {
            let k = kernel().ok_or(-EOPNOTSUPP as i32)?;
            let bytes = unsafe { (k.size)(a) };
            unsafe { (k.init)(fd, a, reserve(bytes)?.cast()) };
        }
        EXTENSION if !header.config().allow_non_buildin_map_types => return Err(-EOPNOTSUPP as i32),
        EXTENSION => {
            reserve(0)?;
            if let Some(alloc) = ops(&plan).and_then(|o| o.alloc) {
                rc = unsafe { alloc(fd, h.name.as_ptr(), a) };
            }
        }
        STACK_TRACE => {
            reserve(n.checked_mul(size as usize + 8).ok_or(INVALID)?)?;
        }
        RINGBUF => {
            reserve(2 * (page + n))?;
        }
        BLOOM_FILTER => {
            reserve((bloom_filter::bits_needed(a.max_ents, plan.hashes.into()) / 8) as usize)?;
        }
        _ => return Err(INVALID),
    }
    let m = slab.ok_or(if rc < 0 { rc } else { oom })?;
    h.len = m.len();
    h.offset = m.offset(0).addr() - header.offset(0).addr();
    return_if!(rc >= 0, Ok(()));
    m.locks().iter().for_each(|l| unsafe { l.destroy() });
    segment::deallocate(m.offset(0));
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
        m.locks().iter().for_each(|l| l.destroy());
        segment::deallocate(m.offset(0));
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
    let seg = segment::mapped()?;
    unsafe { seg.slab(seg.handler(fd, 1)?) }
}

// Project metadata while the descriptor is live. No borrow of the slab escapes.
#[inline(always)]
fn slab_fields<T: Default>(fd: i32, read: impl FnOnce(View<'_, Slab>) -> T) -> T {
    unsafe { map_slab(fd) }.map(read).unwrap_or_default()
}
impl<'a> View<'a, Slab> {
    pub(crate) fn descriptors(&self, ty: i32) -> Option<&'a [AtomicI32]> {
        let n = self.plan.entries as usize;
        return_if!(!matches!(ty, PROG_ARRAY | PERF_EVENT_ARRAY), None);
        return_if!(self.plan.ty != ty, None);
        return_if!(self.plan.bytes != n * 4, None);
        // Both descriptor arrays store aligned 32-bit entries.
        unsafe { self.slice(self.offset, n) }
    }
    #[inline(always)]
    unsafe fn lookup(&self, id: i32, k: Key, cpu: i32, err: &mut i32) -> Data {
        let p = &self.plan;
        let d = self.data();
        let sys = cpu == -1;
        match p.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => unsafe { p.array_lookup(self.bytes(), k, cpu, err) },
            Ok(HASH) => unsafe { hash::lookup_in(self, k, null_mut(), p.slots == 0 && p.lru) },
            Ok(PERCPU_HASH) => {
                return_if!(k.is_null(), fail(err, -ENOENT));
                let off = some_or_return!(p.cpu_offset(cpu).ok(), fail(err, -EINVAL));
                let base = unsafe { hash::lookup_in(self, k, null_mut(), p.lru) };
                return_if!(base.is_null(), fail(err, -ENOENT));
                base.wrapping_add(off)
            }
            Ok(HASH_OF_MAPS) => unsafe {
                let mut inner = 0i32;
                let hit = hash::lookup_in(self, k, (&raw mut inner).cast(), false);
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
            Ok(KERNEL_USER_ARRAY) => {
                kernel().map_or(null_mut(), |o| unsafe { (o.lookup)(p.ty, d.cast(), k) })
            }
            Ok(DEVICE_MAP | EXTENSION) => match ops(p).and_then(|o| o.lookup) {
                Some(f) => unsafe { f(id, k, sys) },
                None if p.backend == DEVICE_MAP => null_mut(),
                None => fail(err, -EOPNOTSUPP),
            },
            _ => fail(err, -EOPNOTSUPP),
        }
    }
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
pub fn ring_view(fd: i32) -> RingView {
    slab_fields(fd, |m| {
        return_if!(m.plan.ty != RINGBUF, RingView::default());
        let page = (m.plan.bytes / 2).saturating_sub(m.plan.entries as usize);
        return_if!(
            page < 8 + size_of::<shm::ring::Claims>() || page & 7 != 0,
            RingView::default()
        );
        let p = m.data();
        RingView {
            data: p.wrapping_add(2 * page),
            tail: p.cast(),
            head: p.wrapping_add(page).cast(),
            cap: m.plan.entries,
        }
    })
}
pub fn map_info(fd: i32) -> Result<(MapAttr, [c_char; 72]), i32> {
    handler_fields(fd, 1, |h| (h.attr, h.name)).ok_or(MISSING)
}
pub fn map_value_size(fd: i32) -> Result<u32, i32> {
    let seg = segment::mapped().ok_or(MISSING)?;
    let h = seg.handler(fd, 1).ok_or(MISSING)?;
    let gpu_threads = h.attr.gpu_thread_count;
    let p = unsafe { seg.slab(h) }.ok_or(MISSING)?.plan;
    let threads = device()
        .filter(|_| p.backend == DEVICE_MAP)
        .map(|d| unsafe { (d.threads)(fd) })
        .filter(|&n| n != 0)
        .unwrap_or(gpu_threads);
    dispatch::value_size(p.ty, p.size, p.ncpu, threads)
}
pub(crate) fn array_data(fd: i32) -> Data {
    slab_fields(fd, |m| {
        return_if!(m.plan.backend != ARRAY || m.plan.bytes == 0, null_mut());
        m.data()
    })
}
#[inline(always)]
pub(crate) unsafe fn lookup(fd: i32, k: Key, sys: bool) -> Key {
    let cpu = if sys { -1 } else { i32::MIN };
    let m = some_or_return!(unsafe { map_slab(fd) }, null_mut());
    unsafe { m.lookup(fd, k, cpu, &mut 0) }
}
pub(crate) unsafe fn map_lookup_percpu(fd: i32, k: Key, cpu: u32) -> Data {
    let m = some_or_return!(unsafe { map_slab(fd) }, null_mut());
    return_if!(cpu >= m.plan.ncpu, null_mut());
    unsafe { m.lookup(fd, k, cpu as i32, &mut 0) }
}
#[inline(always)]
pub(crate) unsafe fn apply(id: i32, op: u32, k: Key, v: Data, f: u64, sys: bool) -> i64 {
    let m = some_or_return!(unsafe { map_slab(id) }, -ENOENT);
    let p = &m.plan;
    let d = m.data();
    match status!(p.route(op, sys, !v.is_null())) {
        ARRAY => unsafe {
            return_if!(op == 4, array::next_key(p.entries, k, v));
            if matches!(p.ty, PERF_EVENT_ARRAY | PROG_ARRAY) {
                return p.fd_store(m.bytes(), k, (op == 1).then_some(v));
            }
            return_if!(op != 1, -EINVAL);
            p.update(m.bytes(), k, v, f, sys)
        },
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
            let _guard = status!(some_or_return!(m.locks().first(), -EINVAL).acquire());
            trie.change(k, v, (op == 1).then_some(f))
        },
        STACK_TRACE => unsafe {
            return_if!(op == 4, stack_trace::next_key(&m, k.cast(), v.cast()));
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
            let value = unsafe { ShmSlice::new(v, p.size as usize) };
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
        DEVICE_MAP | EXTENSION => unsafe {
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
            return_if!(len != array::stride(p.size) * p.ncpu as usize, INVALID);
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
    DEVICE
        .compare_exchange(current, ptr, Release, Acquire)
        .err()
        .is_none_or(|p| p == ptr)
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
    let m = some_or_return!(unsafe { map_slab(fd) }, INVALID);
    return_if!(m.plan.ty != 1004, INVALID);
    kernel().map_or(-sys::ENOTSUP as i32, |k| unsafe {
        (k.output)(m.data().cast(), data, len) as i32
    })
}
pub(crate) unsafe fn kernel_run(fd: i32, ctx: crate::Ptr, len: usize, out: &mut u64) -> i64 {
    kernel().map_or(-sys::ENOTSUP, |k| unsafe { (k.run)(fd, ctx, len, out) })
}
