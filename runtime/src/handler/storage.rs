// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use crate::map::dispatch::*;
use crate::map::{Data as Ptr, Key};
use crate::sys::EOPNOTSUPP;
use crate::{
    map::{
        array, bloom_filter, dispatch, hash, lpm_trie::Header as Trie, queue, stack_trace, Data,
    },
    prog::helpers::algorithms::EFAULT,
    shm::{lock::ShmLock, segment},
    sys::{self, fail, EINVAL},
    *,
};
use core::sync::atomic::{Ordering::*, *};
#[derive(Clone, Copy, Default)]
pub struct MapOps {
    pub alloc: Option<unsafe extern "C" fn(i32, Name, MapAttr) -> i32>,
    pub free: Option<unsafe extern "C" fn(i32)>,
    pub lookup: Option<unsafe extern "C" fn(i32, Key, bool) -> Ptr>,
    pub update: Option<unsafe extern "C" fn(i32, Key, Key, u64, bool) -> i64>,
    pub delete: Option<unsafe extern "C" fn(i32, Key, bool) -> i64>,
    pub next: Option<unsafe extern "C" fn(i32, Key, Ptr, bool) -> i32>,
}
// The backend sizes its buffers while the slot is still unpublished.
// The reservation callback is synchronous and only valid during create.
type ReserveGpu = unsafe extern "C" fn(Ptr, usize) -> Ptr;
// Stable Rust has no weak linkage attribute. Alias each C symbol to a
// signature-matched CPU default; the linked backend overrides it directly.
macro_rules! weak_gpu {
    ($($name:ident($($arg:ty),*) -> $ret:ty = $default:expr;)*) => {
        extern "C" {
            $(fn $name($(_: $arg),*) -> $ret;)*
        }
        mod cpu {
            use super::*;
            $(
                extern "C" fn $name($(_: $arg),*) -> $ret { $default }
                #[cfg(not(target_vendor = "apple"))]
                core::arch::global_asm!(
                    concat!(".weak ", stringify!($name), "\n.set ", stringify!($name), ", {}"),
                    sym $name
                );
                #[cfg(target_vendor = "apple")]
                core::arch::global_asm!(
                    concat!(".globl _", stringify!($name), "\n.weak_definition _", stringify!($name),
                            "\n.set _", stringify!($name), ", {}"),
                    sym $name
                );
            )*
        }
    };
}
pub(crate) use weak_gpu;
weak_gpu! {
    bpftime_gpu_map_create(i32, *const MapAttr, Ptr, ReserveGpu) -> i32 = -EOPNOTSUPP as i32;
    bpftime_gpu_map_close(Ptr) -> () = ();
    bpftime_gpu_map_destroy(Ptr) -> () = ();
    bpftime_gpu_map_lookup(i32, Key, bool) -> Ptr = null_mut();
    bpftime_gpu_map_update(i32, Key, Key, u64, bool) -> i64 = -EOPNOTSUPP;
    bpftime_gpu_map_delete(i32, Key, bool) -> i64 = -EOPNOTSUPP;
    bpftime_gpu_map_next_key(i32, Key, Ptr, bool) -> i32 = -EOPNOTSUPP as i32;
    bpftime_gpu_map_thread_count(i32) -> u64 = 0;
    bpftime_gpu_before_shm_unmap() -> () = ();
    bpftime_gpu_unregister_host_memory(Ptr) -> () = ();
}

pub(super) unsafe fn gpu_before_unmap() {
    unsafe { bpftime_gpu_before_shm_unmap() };
    unsafe { bpftime_gpu_unregister_host_memory(segment::base()) };
}

// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [Option<MapOps>; MAP_TYPE_MAX as usize] = [None; MAP_TYPE_MAX as usize];
pub unsafe fn register_map_ops(ty: i32, ops: MapOps) -> i32 {
    return_if!(!(0..MAP_TYPE_MAX).contains(&ty), -1);
    unsafe { OPS[ty as usize] = Some(ops) };
    0
}
#[repr(C)]
pub(crate) struct Slab {
    refs: AtomicU32,
    seed: u32,
    state: AtomicU64,
    offset: usize,
    locks: usize,
    plan: MapPlan,
}
impl Slab {
    pub(crate) fn retain(&self) {
        self.refs.fetch_add(1, AcqRel);
    }
    // The locks and data follow the header, outside the extent of &Slab.
    fn base(&self) -> Ptr {
        segment::base().with_addr(core::ptr::from_ref(self).addr())
    }
    fn data(&self) -> Ptr {
        self.base().wrapping_add(self.offset)
    }
    fn queue(&self) -> QueueStackMap {
        QueueStackMap {
            data: self.data(),
            is_stack: self.plan.ty == STACK,
            max_entries: self.plan.entries,
            value_size: self.plan.size,
            state: self.state.as_ptr(),
        }
    }
    fn bloom(&self) -> BloomFilter {
        BloomFilter {
            bits: self.data(),
            value_size: self.plan.size,
            nr_hashes: self.plan.hashes.into(),
            bit_mask: (self.plan.bytes * 8 - 1) as u32,
            seed: self.seed,
            algo: 1,
        }
    }
}
fn ops(p: &MapPlan) -> Option<MapOps> {
    return_if!(p.backend != EXTENSION, None);
    return_if!(!(0..MAP_TYPE_MAX).contains(&p.ty), None);
    // SAFETY: registration excludes dispatch. Copy only a checked slot.
    unsafe { OPS[p.ty as usize] }
}
pub(super) unsafe fn create(h: &mut Handler, fd: i32, alias: Option<i32>) -> Result<(), i32> {
    if let Some(id) = alias {
        let old = unsafe { get(id, 1) }.ok_or(-sys::EBADF)?;
        (h.attr, h.name, h.ty) = (old.attr, old.name, old.ty);
        let slab = unsafe { old.slab() }.ok_or(-sys::EBADF)?;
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
    let a = h.attr;
    let header = unsafe { segment::header() }.ok_or(MISSING)?;
    let page = header.page;
    let (size, n) = (a.value_size, a.max_ents);
    let mut plan = dispatch::plan(a, page);
    plan.id = fd;
    let mut trie = None;
    plan.bytes = match plan.backend {
        e if e < 0 => return Err(e),
        LPM_TRIE => {
            let (header, len) = Trie::layout(&plan).ok_or(INVALID)?;
            trie = Some(header);
            len
        }
        STACK_TRACE => (n as usize).checked_mul(size as usize + 8).ok_or(INVALID)?,
        KERNEL_USER_ARRAY => unsafe { (kernel().ok_or(-EOPNOTSUPP as i32)?.size)(a) },
        RINGBUF => 2 * (page + n as usize),
        BLOOM_FILTER => (bloom_filter::bits_needed(n, plan.hashes.into()) / 8) as usize,
        EXTENSION if !header.config.allow_non_buildin_map_types => return Err(-EOPNOTSUPP as i32),
        _ => plan.bytes,
    };
    let mem = null_mut();
    let mut request = Reservation { plan, page, mem };
    let ctx = (&raw mut request).cast();
    let mut rc = 0;
    if plan.backend == GPU_HASH {
        rc = unsafe { bpftime_gpu_map_create(fd, &a, ctx, reserve) };
    } else {
        unsafe { reserve(ctx, plan.bytes) };
    }
    let err = if rc < 0 { rc } else { -sys::ENOMEM as i32 };
    let m = unsafe { request.mem.as_mut() }.ok_or(err)?;
    h.len = m.offset + m.plan.bytes;
    h.offset = request.mem.addr() - segment::base().addr();
    let d = m.data();
    match (plan.backend, trie) {
        (HASH, _) => unsafe { hash::init(d, &plan) },
        (ARRAY, _) if matches!(plan.array_kind, 2 | 3) => unsafe { d.write_bytes(255, plan.bytes) },
        (LPM_TRIE, Some(header)) => unsafe { d.cast::<Trie>().write(header) },
        (BLOOM_FILTER, _) if a.flags & 64 == 0 => m.seed = sys::bloom_seed(),
        (KERNEL_USER_ARRAY, _) => unsafe {
            (kernel().ok_or(-EOPNOTSUPP as i32)?.init)(fd, a, d.cast())
        },
        (EXTENSION, _) => {
            if let Some(alloc) = ops(&plan).and_then(|o| o.alloc) {
                rc = unsafe { alloc(fd, h.name.as_ptr(), a) };
            }
        }
        _ => {}
    }
    if rc < 0 {
        for l in m.locks() {
            unsafe { l.destroy() }
        }
        segment::deallocate(request.mem.cast());
        return Err(rc);
    }
    Ok(())
}
struct Reservation {
    plan: MapPlan,
    page: usize,
    mem: *mut Slab,
}
fn slab_layout(backend: i32, page: usize) -> Option<(usize, usize)> {
    let locks = match backend {
        HASH => hash::STRIPES,
        LPM_TRIE | QUEUE | GPU_HASH => 1,
        _ => 0,
    };
    let align = if backend == RINGBUF { page } else { 8 };
    let header = size_of::<Slab>() + locks * size_of::<ShmLock>();
    Some((locks, sys::align_up(header, align)?))
}
unsafe extern "C" fn reserve(ctx: Ptr, bytes: usize) -> Ptr {
    let r = unsafe { &mut *ctx.cast::<Reservation>() };
    return_if!(!r.mem.is_null(), null_mut());
    let (locks, offset) = some_or_return!(slab_layout(r.plan.backend, r.page), null_mut());
    let len = some_or_return!(offset.checked_add(bytes), null_mut());
    let mem = some_or_return!(segment::allocate(len, r.page), null_mut());
    let m = unsafe { &mut *mem.cast::<Slab>() };
    m.refs.store(1, Release);
    (m.offset, m.locks) = (offset, locks);
    m.plan = MapPlan { bytes, ..r.plan };
    if !m.locks().iter().all(|l| unsafe { l.init() }) {
        segment::deallocate(mem);
        return null_mut();
    }
    r.mem = mem.cast();
    m.data()
}

impl Handler {
    pub(super) unsafe fn slab(&self) -> Option<&Slab> {
        let m = unsafe { sys::shm::payload::<Slab>(self.offset, self.len)?.as_ref() }?;
        // The published length covers the header, aligned locks and all map data.
        return_if!(m.offset & 7 != 0, None);
        let room = m.offset.checked_sub(size_of::<Slab>())?;
        (m.locks <= room / size_of::<ShmLock>()
            && m.plan.bytes <= self.len.checked_sub(m.offset)?)
        .then_some(m)
    }
}
fn release_ref(refs: &AtomicU32, destroy: impl FnOnce()) {
    if refs.fetch_sub(1, AcqRel) == 1 {
        destroy()
    }
}
pub(crate) unsafe fn release_map(m: &Slab) {
    release_ref(&m.refs, || {
        if m.plan.backend == KERNEL_USER_ARRAY {
            if let Some(k) = kernel() {
                unsafe { (k.drop)(m.plan.ty, m.data().cast()) }
            }
        } else if m.plan.backend == GPU_HASH && m.plan.bytes != 0 {
            // Descriptors and links share the same view until the last release.
            unsafe { bpftime_gpu_map_close(m.data()) };
            unsafe { bpftime_gpu_map_destroy(m.data()) }
        } else if let Some(f) = ops(&m.plan).and_then(|o| o.free) {
            unsafe { f(m.plan.id) }
        }
        for l in m.locks() {
            unsafe { l.destroy() }
        }
        segment::deallocate(m.base());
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
pub(crate) unsafe fn map_slab(fd: i32) -> Option<&'static Slab> {
    unsafe { get(fd, 1)?.slab() }
}
// Project metadata while the descriptor is live. No borrow of the slab escapes.
fn slab_fields<T>(fd: i32, f: impl FnOnce(&Slab) -> T) -> Option<T> {
    unsafe { map_slab(fd) }.map(f)
}
use sys::task::scratch;
impl Slab {
    fn locks(&self) -> &[ShmLock] {
        // SAFETY: reserve places exactly self.locks aligned locks after the header.
        let start = self.base().wrapping_add(size_of::<Self>());
        unsafe { core::slice::from_raw_parts(start.cast(), self.locks) }
    }
    fn trace(&self) -> Option<StackTraceMap<'_>> {
        return_if!(self.plan.ty != STACK_TRACE, None);
        // The slab bounds cover every row, including its state word.
        let rows = unsafe { core::slice::from_raw_parts(self.data().cast(), self.plan.bytes / 8) };
        Some(StackTraceMap(&self.plan, rows))
    }
    pub(crate) fn descriptors(&self, ty: i32) -> Option<&[AtomicI32]> {
        let n = self.plan.entries as usize;
        return_if!(!matches!(ty, PROG_ARRAY | 4) || self.plan.ty != ty, None);
        return_if!(self.plan.bytes != n * 4, None);
        // Both descriptor arrays store aligned 32-bit entries.
        Some(unsafe { core::slice::from_raw_parts(self.data().cast(), n) })
    }
    #[inline(always)]
    unsafe fn lookup(&self, id: i32, k: Key, sys: bool, err: &mut i32) -> Ptr {
        let p = &self.plan;
        let d = self.data();
        match p.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => unsafe { p.array_lookup(d, k, if sys { -1 } else { i32::MIN }, err) },
            Ok(HASH) => unsafe { hash::lookup(d, k, null_mut(), p.slots == 0 && p.lru) },
            Ok(PERCPU_HASH) => unsafe { p.cpu_lookup(d, k, my_sched_getcpu() as u32, err) },
            Ok(HASH_OF_MAPS) => {
                let mut inner = 0i32;
                let out = core::ptr::from_mut(&mut inner).cast();
                let hit = unsafe { hash::lookup(d, k, out, false) };
                return_if!(hit.is_null() || inner == 0, null_mut());
                return_if!(!sys, inner as usize as Ptr);
                let slot = scratch();
                return_if!(slot.is_null(), null_mut());
                unsafe { slot.write(inner) };
                slot.cast()
            }
            Ok(LPM_TRIE) => {
                let h = some_or_return!(unsafe { Trie::at(d) }, fail(err, -EINVAL));
                let p = some_or_return!(unsafe { h.prefix(k) }, fail(err, -EINVAL));
                *err = 0;
                unsafe { h.lookup(k, p, err) }
            }
            Ok(QUEUE) => {
                let mut v = null_mut();
                some_or_return!(self.locks().first(), null_mut()).with_lock(true, || {
                    v = self.queue().front(self.state.load(Acquire));
                    0
                });
                v
            }
            Ok(STACK_TRACE) if !k.is_null() => {
                let h = some_or_return!(self.trace(), null_mut());
                stack_trace::lookup(&h, unsafe { sys::read_key(k) }).cast()
            }
            Ok(KERNEL_USER_ARRAY) => {
                kernel().map_or(null_mut(), |o| unsafe { (o.lookup)(p.ty, d.cast(), k) })
            }
            Ok(GPU_HASH) => unsafe { bpftime_gpu_map_lookup(id, k, sys) },
            Ok(EXTENSION) => ops(p)
                .and_then(|o| o.lookup)
                .map_or_else(|| fail(err, -EOPNOTSUPP), |f| unsafe { f(id, k, sys) }),
            _ => fail(err, -EOPNOTSUPP),
        }
    }
}
pub fn bpftime_map_storage(fd: i32) -> Ptr {
    slab_fields(fd, |m| {
        return_if!(m.plan.backend == GPU_HASH && m.plan.bytes == 0, null_mut());
        m.data()
    })
    .unwrap_or(null_mut())
}
pub fn with_map_lock<T>(fd: i32, index: usize, use_lock: impl FnOnce(&ShmLock) -> T) -> Option<T> {
    slab_fields(fd, |m| m.locks().get(index).map(use_lock))?
}
pub(crate) struct StackTraceMap<'a>(&'a MapPlan, &'a [AtomicU64]);
impl StackTraceMap<'_> {
    pub(crate) fn entries(&self) -> u32 {
        self.0.entries
    }
    pub(crate) fn slot(&self, key: u32) -> Option<(&AtomicU64, &[AtomicU64])> {
        return_if!(key >= self.entries(), None);
        let stride = 1 + self.0.size as usize / 8;
        let start = key as usize * stride;
        self.1.get(start..start + stride)?.split_first()
    }
}
pub(crate) unsafe fn stack_map(fd: i32) -> Option<StackTraceMap<'static>> {
    unsafe { map_slab(fd) }?.trace()
}
pub fn ring_view(fd: i32) -> RingView {
    slab_fields(fd, |m| {
        return_if!(m.plan.ty != RINGBUF, RingView::default());
        let page = (m.plan.bytes / 2).saturating_sub(m.plan.entries as usize);
        return_if!(page < 8 || page & 7 != 0, RingView::default());
        let p = m.data();
        RingView {
            data: p.wrapping_add(2 * page),
            tail: p.cast(),
            head: p.wrapping_add(page).cast(),
            cap: m.plan.entries,
        }
    })
    .unwrap_or_default()
}
pub fn map_info(fd: i32) -> Result<(MapAttr, [c_char; 72]), i32> {
    handler_fields(fd, 1, |h| (h.attr, h.name)).ok_or(MISSING)
}
pub fn map_value_size(fd: i32) -> Result<u32, i32> {
    let p = slab_fields(fd, |m| m.plan).ok_or(MISSING)?;
    let mut threads = 0;
    if p.backend == GPU_HASH {
        threads = unsafe { bpftime_gpu_map_thread_count(fd) };
        if threads == 0 {
            threads = handler_fields(fd, 1, |h| h.attr.gpu_thread_count).ok_or(MISSING)?;
        }
    }
    dispatch::value_size(p.ty, p.size, p.ncpu, threads)
}
pub(crate) fn array_data(fd: i32) -> Ptr {
    slab_fields(fd, |m| {
        return_if!(m.plan.backend != ARRAY || m.plan.bytes == 0, null_mut());
        m.data()
    })
    .unwrap_or(null_mut())
}
pub(crate) unsafe fn lookup(fd: i32, k: Key, sys: bool) -> Key {
    unsafe { map_slab(fd) }.map_or(null_mut(), |m| unsafe { m.lookup(fd, k, sys, &mut 0) })
}
pub(crate) unsafe fn map_lookup_percpu(fd: i32, k: Key, cpu: u32) -> Ptr {
    let m = some_or_return!(unsafe { map_slab(fd) }, null_mut());
    let p = &m.plan;
    return_if!(cpu >= p.ncpu, null_mut());
    match p.backend {
        ARRAY => unsafe { p.array_lookup(m.data(), k, cpu as i32, &mut 0) },
        HASH => unsafe { p.cpu_lookup(m.data(), k, cpu, &mut 0) },
        _ => null_mut(),
    }
}
#[inline(always)]
pub(crate) unsafe fn apply(id: i32, op: u32, k: Key, v: Ptr, f: u64, sys: bool) -> i64 {
    let m = some_or_return!(unsafe { map_slab(id) }, -sys::ENOENT);
    let p = &m.plan;
    let d = m.data();
    match status!(p.route(op, sys, !v.is_null())) {
        ARRAY if op == 1 => unsafe { p.array_update(d, k, v, f, sys) },
        ARRAY if op == 4 => unsafe { array::next_key(p.entries, k, v) },
        ARRAY => unsafe { p.fd_store(d, k, None) },
        HASH if op == 4 => (unsafe { hash::next_key(d, k, v) }) as i64,
        HASH => {
            let locks = m.locks();
            if op != 1 {
                let bytes = p.ncpu as usize * array::stride(p.size);
                return unsafe { hash::erase(d, locks, k, v, bytes) };
            }
            let (flags, offset, size) = status!(p.hash_slice(sys, f));
            unsafe { hash::update(d, locks, sys, k, v, flags, (offset, size)) }
        }
        LPM_TRIE => {
            let trie = some_or_return!(unsafe { Trie::at(d) }, -EINVAL);
            if op == 4 {
                return_if!(v.is_null(), -EINVAL);
                return_if!(!k.is_null(), -sys::ENOENT);
                return (unsafe { trie.first_key(v) }) as i64;
            }
            some_or_return!(m.locks().first(), -EINVAL).with_lock(true, move || {
                return_if!(op == 1, unsafe { trie.update(k, v, f) });
                unsafe { trie.delete(k) }
            })
        }
        STACK_TRACE => {
            let h = &some_or_return!(m.trace(), -EINVAL);
            return_if!(op == 4, unsafe {
                stack_trace::next_key(h, k.cast(), v.cast())
            });
            return_if!(k.is_null(), -EINVAL);
            unsafe { stack_trace::remove(h, sys::read_key(k), v.cast()) }
        }
        QUEUE => some_or_return!(m.locks().first(), -EINVAL).with_lock(true, move || {
            let h = &mut m.queue();
            return_if!(matches!(op, 1 | 5), unsafe { queue::push(h, v, f) });
            unsafe { queue::read(h, v, op != 6) }
        }),
        BLOOM_FILTER => unsafe { m.bloom().apply(v, (op != 6).then_some(f)) },
        KERNEL_USER_ARRAY => {
            let o = some_or_return!(kernel(), -EOPNOTSUPP);
            match op {
                1 => unsafe { (o.update)(p.ty, d.cast(), k, v, f) },
                4 => unsafe { (o.next)(p.ty, d.cast(), k, v) }.into(),
                _ => unsafe { (o.delete)(p.ty, d.cast(), k) },
            }
        }
        GPU_HASH => match op {
            1 => unsafe { bpftime_gpu_map_update(id, k, v, f, sys) },
            4 => unsafe { bpftime_gpu_map_next_key(id, k, v, sys) }.into(),
            _ => unsafe { bpftime_gpu_map_delete(id, k, sys) },
        },
        EXTENSION => {
            let ops = some_or_return!(ops(p), -EOPNOTSUPP);
            match op {
                1 => ops.update.map(|fun| unsafe { fun(id, k, v, f, sys) }),
                4 => ops.next.map(|fun| unsafe { fun(id, k, v, sys) }.into()),
                _ => ops.delete.map(|fun| unsafe { fun(id, k, sys) }),
            }
            .unwrap_or(-EOPNOTSUPP)
        }
        _ => -EOPNOTSUPP,
    }
}
pub fn bpftime_map_refs(fd: i32) -> u32 {
    slab_fields(fd, |m| m.refs.load(Acquire)).unwrap_or(0)
}
pub unsafe fn bpftime_map_lookup(fd: i32, k: Key, err: &mut i32) -> Key {
    unsafe { some_or_return!(map_slab(fd), fail(err, -sys::ENOENT)).lookup(fd, k, true, err) }
}

/// Copy a syscall result while matching the shared slot's atomic widths.
pub unsafe fn map_lookup_copy(fd: i32, k: Key, out: Ptr, len: usize) -> i32 {
    let m = some_or_return!(unsafe { map_slab(fd) }, MISSING);
    let mut err = 0;
    let src = unsafe { m.lookup(fd, k, true, &mut err) };
    return_if!(src.is_null(), if err < 0 { err } else { MISSING });
    return_if!(out.is_null(), -EFAULT as i32);
    let p = &m.plan;
    match p.backend {
        ARRAY if p.array_kind == 1 => {
            return_if!(len != array::stride(p.size) * p.ncpu as usize, INVALID);
            p.cpu_parts(move |off, n| unsafe {
                sys::atomic_load_bytes(src.add(off), out.add(off), n)
            })
        }
        ARRAY | QUEUE | STACK_TRACE => unsafe { sys::atomic_load_bytes(src, out, len) },
        _ => unsafe { core::ptr::copy(src, out, len) },
    }
    0
}
impl MapPlan {
    unsafe fn cpu_lookup(&self, d: Data, k: Key, cpu: u32, err: &mut i32) -> Data {
        return_if!(d.is_null() || k.is_null(), fail(err, -sys::ENOENT));
        return_if!(cpu >= self.slots, fail(err, -EINVAL));
        let base = unsafe { hash::lookup(d, k, null_mut(), true) };
        return_if!(base.is_null(), fail(err, -sys::ENOENT));
        // Map creation checked the full slot count and stride product.
        base.wrapping_add(cpu as usize * array::stride(self.size))
    }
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
    return_if!(map_type(fd) != 1004, INVALID);
    kernel().map_or(-sys::ENOTSUP as i32, |k| {
        (unsafe { (k.output)(bpftime_map_storage(fd).cast(), data, len) }) as i32
    })
}
pub(crate) unsafe fn kernel_run(fd: i32, ctx: crate::Ptr, len: usize, out: &mut u64) -> i64 {
    kernel().map_or(-sys::ENOTSUP, |k| unsafe { (k.run)(fd, ctx, len, out) })
}
