// SPDX-License-Identifier: MIT
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use super::*;
use crate::map::dispatch::*;
use crate::sys::EOPNOTSUPP;
type Ptr = *mut u8;
type Key = *const u8;
type Update = unsafe fn(i32, Key, Key, u64, bool) -> i64;
type Next = unsafe fn(i32, Key, Ptr, bool) -> i32;
#[derive(Clone, Copy, Default)]
pub struct MapOps {
    pub alloc: Option<unsafe fn(i32, Name, MapAttr) -> i32>,
    pub free: Option<unsafe fn(i32)>,
    pub lookup: Option<unsafe fn(i32, Key, bool) -> Ptr>,
    pub update: Option<Update>,
    pub delete: Option<unsafe fn(i32, Key, bool) -> i64>,
    pub next: Option<Next>,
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

pub(crate) unsafe fn gpu_before_unmap() {
    bpftime_gpu_before_shm_unmap();
    bpftime_gpu_unregister_host_memory(segment::base());
}

// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [MapOps; MAP_TYPE_MAX as usize] = [MapOps {
    alloc: None,
    free: None,
    lookup: None,
    update: None,
    delete: None,
    next: None,
}; MAP_TYPE_MAX as usize];
fn slot(ty: i32) -> *mut MapOps {
    return_if!(!(0..MAP_TYPE_MAX).contains(&ty), null_mut());
    (&raw mut OPS).cast::<MapOps>().wrapping_add(ty as usize)
}
pub unsafe fn register_ops(ty: i32, ops: MapOps) -> i32 {
    let dst = slot(ty);
    return_if!(dst.is_null(), -1);
    dst.write(ops);
    0
}
#[repr(C)]
pub(crate) struct Slab {
    refs: AtomicU32,
    seed: u32,
    state: u64,
    offset: usize,
    locks: usize,
    plan: MapPlan,
}
impl Slab {
    // The locks and data follow the header, outside the extent of &Slab.
    fn base(&self) -> Ptr {
        segment::base().with_addr(core::ptr::from_ref(self).addr())
    }
    unsafe fn locks(&self) -> &[ShmLock] {
        core::slice::from_raw_parts(self.base().add(size_of::<Slab>()).cast(), self.locks)
    }
    fn data(&self) -> Ptr {
        self.base().wrapping_add(self.offset)
    }
    fn queue(&self) -> QueueStackMap {
        QueueStackMap {
            data: self.data(),
            is_stack: (self.plan.ty == STACK).into(),
            max_entries: self.plan.entries,
            value_size: self.plan.size,
            state: (&raw const self.state).cast_mut(),
        }
    }
    fn trace(&self) -> StackTraceMap {
        let p = &self.plan;
        StackTraceMap {
            slots: self.data().cast(),
            ..stack_trace::trace_plan(p.key, p.size, p.entries)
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
unsafe fn ops(p: &MapPlan) -> Option<&'static MapOps> {
    match p.backend {
        EXTENSION | PROG_ARRAY => slot(p.ty).as_ref(),
        _ => None,
    }
}
pub(crate) unsafe fn create_slab(h: &mut Handler, fd: i32, a: &HandlerInit) -> Result<(), i32> {
    if a.payload.is_null() {
        let old = get(a.id, 1).ok_or(-sys::EBADF)?;
        h.attr = old.attr;
        h.name = old.name;
        h.ty = old.ty;
        let slab = old.slab().ok_or(-sys::EBADF)?;
        // A descriptor move must retain the original GPU allocation and IPC
        // handle. Only external descriptor-backed maps need a new binding.
        if !matches!(slab.plan.backend, EXTENSION | KERNEL_USER_ARRAY)
            && slab.plan.ty != GPU_KERNEL_SHARED_ARRAY_MAP
        {
            slab.refs.fetch_add(1, AcqRel);
            h.offset = old.offset;
            h.len = old.len;
            return Ok(());
        }
    } else {
        h.attr = a.payload.cast::<MapAttr>().read_unaligned();
        h.ty = h.attr.ty
    }
    let a = h.attr;
    let page = segment::header().ok_or(-sys::ENOENT as i32)?.page;
    let (key, size, n) = (a.key_size, a.value_size, a.max_ents);
    let mut plan = dispatch::plan(a.ty, key, size, n, a.flags, a.map_extra, page);
    plan.id = fd;
    let locks = match plan.backend {
        HASH => hash::STRIPES,
        LPM_TRIE | QUEUE | GPU_HASH => 1,
        _ => 0,
    };
    plan.bytes = match plan.backend {
        e if e < 0 => return Err(e),
        LPM_TRIE => lpm_trie::required_bytes(key, size, n),
        STACK_TRACE => stack_trace::layout(n, size / 8).ok_or(-EINVAL as i32)?.2,
        KERNEL_USER_ARRAY => (kernel().ok_or(-EOPNOTSUPP as i32)?.size)(a),
        RINGBUF => 2 * (page + n as usize),
        BLOOM_FILTER => (bloom_filter::bits_needed(n, plan.hashes.into()) / 8) as usize,
        EXTENSION if !(*shm::config()).allow_non_buildin_map_types => {
            return Err(-EOPNOTSUPP as i32)
        }
        _ => plan.bytes,
    };
    let align = if plan.backend == RINGBUF { page } else { 8 };
    let offset = sys::align_up(size_of::<Slab>() + locks * size_of::<ShmLock>(), align)
        .ok_or(-sys::ENOMEM as i32)?;
    let mut request = Reservation {
        plan,
        offset,
        locks,
        page,
        mem: null_mut(),
    };
    let ctx = (&raw mut request).cast();
    let mut rc = if plan.backend == GPU_HASH {
        bpftime_gpu_map_create(fd, &a, ctx, reserve)
    } else {
        reserve(ctx, plan.bytes);
        0
    };
    let m = request
        .mem
        .as_mut()
        .ok_or(if rc < 0 { rc } else { -sys::ENOMEM as i32 })?;
    h.len = offset + m.plan.bytes;
    h.offset = request.mem.addr() - segment::base().addr();
    let d = m.data();
    match plan.backend {
        HASH | ARRAY => map_init_data(&plan, d),
        LPM_TRIE => {
            rc = lpm_trie::init((key, size, n), plan.bytes, |h| d.cast::<Trie>().write(h)) as i32;
        }
        BLOOM_FILTER if a.flags & 64 == 0 => m.seed = sys::bloom_seed(),
        KERNEL_USER_ARRAY => (kernel().ok_or(-EOPNOTSUPP as i32)?.init)(fd, a, d.cast()),
        EXTENSION => {
            if let Some(alloc) = ops(&plan).and_then(|o| o.alloc) {
                rc = alloc(fd, h.name.as_ptr(), a);
            }
        }
        _ => {}
    }
    if rc < 0 {
        for l in m.locks() {
            l.destroy()
        }
        segment::deallocate(request.mem.cast());
        return Err(rc);
    }
    Ok(())
}
struct Reservation {
    plan: MapPlan,
    offset: usize,
    locks: usize,
    page: usize,
    mem: *mut Slab,
}
unsafe extern "C" fn reserve(ctx: Ptr, bytes: usize) -> Ptr {
    let r = &mut *ctx.cast::<Reservation>();
    return_if!(!r.mem.is_null(), null_mut());
    let len = some_or_return!(r.offset.checked_add(bytes), null_mut());
    let mem = some_or_return!(segment::allocate(len, r.page), null_mut());
    let m = &mut *mem.cast::<Slab>();
    m.refs.store(1, Release);
    m.offset = r.offset;
    m.locks = r.locks;
    m.plan = MapPlan { bytes, ..r.plan };
    if !m.locks().iter().all(|l| l.init()) {
        segment::deallocate(mem);
        return null_mut();
    }
    r.mem = mem.cast();
    m.data()
}

impl Handler {
    unsafe fn slab(&self) -> Option<&Slab> {
        let p = self.data().cast::<Slab>();
        return_if!(self.len < size_of::<Slab>() || !p.is_aligned(), None);
        p.as_ref()
    }
}
pub(crate) unsafe fn drop_map(h: &Handler) {
    if let Some(m) = h.slab() {
        release_map(m)
    }
}
fn release_ref(refs: &AtomicU32, destroy: impl FnOnce()) {
    if refs.fetch_sub(1, AcqRel) == 1 {
        destroy()
    }
}
unsafe fn release_map(m: &Slab) {
    release_ref(&m.refs, || {
        if m.plan.backend == KERNEL_USER_ARRAY {
            if let Some(k) = kernel() {
                (k.drop)(m.plan.ty, m.data().cast())
            }
        } else if m.plan.backend == GPU_HASH && m.plan.bytes != 0 {
            // Descriptors and links share the same view until the last release.
            bpftime_gpu_map_close(m.data());
            bpftime_gpu_map_destroy(m.data())
        } else if let Some(f) = ops(&m.plan).and_then(|o| o.free) {
            f(m.plan.id)
        }
        for l in m.locks() {
            l.destroy()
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
unsafe fn map(fd: i32) -> Option<&'static Slab> {
    get(fd, 1)?.slab()
}
pub(crate) unsafe fn scratch() -> *mut i32 {
    &raw mut (*tls()).scratch
}
impl MapPlan {
    #[inline(always)]
    pub(crate) unsafe fn lookup(&self, id: i32, r: &Slab, k: Key, sys: bool, err: *mut i32) -> Ptr {
        let d = r.data();
        match self.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => array_lookup(self, d, k, if sys { -1 } else { i32::MIN }, err),
            Ok(HASH) => hash::lookup(d, k, null_mut(), self.slots == 0 && self.lru),
            Ok(PERCPU_HASH) => {
                self.cpu_lookup(d, k, platform::my_sched_getcpu() as u32, self.slots, err)
            }
            Ok(HASH_OF_MAPS) => {
                let mut inner = 0i32;
                let out = core::ptr::from_mut(&mut inner).cast();
                return_if!(
                    hash::lookup(d, k, out, false).is_null() || inner == 0,
                    null_mut()
                );
                return_if!(!sys, inner as usize as Ptr);
                let slot = scratch();
                slot.write(inner);
                slot.cast()
            }
            Ok(LPM_TRIE) => {
                let (h, p) = some_or_return!(
                    lpm_trie::checked_key(Trie::at(d), sys::read_key(k)),
                    fail(err, -EINVAL)
                );
                write_out(err, 0);
                h.lookup(k, p, err)
            }
            Ok(QUEUE) => {
                let mut v = null_mut();
                r.locks().get_unchecked(0).with_lock(true, sys, || {
                    let mut h = r.queue();
                    v = queue::lookup(&mut h);
                    0
                });
                v
            }
            Ok(STACK_TRACE) if !k.is_null() => {
                stack_trace::lookup(&r.trace(), sys::read_key(k)).cast()
            }
            Ok(KERNEL_USER_ARRAY) => {
                kernel().map_or(null_mut(), |o| (o.lookup)(self.ty, d.cast(), k))
            }
            Ok(GPU_HASH) => bpftime_gpu_map_lookup(id, k, sys),
            Ok(EXTENSION) => ops(self)
                .and_then(|o| o.lookup)
                .map_or_else(|| fail(err, -EOPNOTSUPP), |f| f(id, k, sys)),
            _ => fail(err, -EOPNOTSUPP),
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn apply(
        &self,
        (id, r): (i32, &Slab),
        op: u32,
        k: Key,
        v: Ptr,
        f: u64,
        sys: bool,
    ) -> i64 {
        let d = r.data();
        let kind = self.array_kind.into();
        let action = match self.route(op, sys, !v.is_null()) {
            Ok(a) => a,
            Err(rc) => return rc,
        };
        match action {
            ARRAY if op == 1 => array_update(self, d, k, v, f, if sys { -1 } else { i32::MIN }),
            ARRAY if op == 4 => array::next_key(self.entries, k, v),
            ARRAY => array::delete(d, kind, self.entries, k),
            HASH if op == 4 => hash::next_key(d, k, v) as i64,
            HASH => {
                let slice = match self.hash_slice(op, sys, f) {
                    Ok(slice) => slice,
                    Err(rc) => return rc,
                };
                let locks = r.locks();
                return_if!(op != 1, hash::erase(d, locks, sys, k, v, slice.2));
                hash::update(d, locks, sys, k, v, slice.0, (slice.1, slice.2))
            }
            LPM_TRIE => {
                let trie = some_or_return!(Trie::at(d), -EINVAL);
                if op == 4 {
                    return_if!(v.is_null(), -EINVAL);
                    return_if!(!k.is_null(), -sys::ENOENT);
                    return trie.first_key(v) as i64;
                }
                r.locks().get_unchecked(0).with_lock(true, sys, move || {
                    let (h, prefix) = some_or_return!(
                        lpm_trie::checked_key(Some(trie), sys::read_key(k)),
                        -EINVAL
                    );
                    if op == 1 {
                        h.update(k, prefix, v, f)
                    } else {
                        h.delete(k, prefix)
                    }
                })
            }
            STACK_TRACE => {
                let h = &r.trace();
                if op == 4 {
                    stack_trace::next_key(h, k.cast(), v.cast())
                } else if k.is_null() {
                    -EINVAL
                } else {
                    stack_trace::remove(h, sys::read_key(k), v.cast())
                }
            }
            QUEUE => r.locks().get_unchecked(0).with_lock(true, sys, move || {
                let h = &mut r.queue();
                if op == 1 || op == 5 {
                    queue::push(h, v, f)
                } else {
                    queue::read(h, v, (op != 6).into())
                }
            }),
            BLOOM_FILTER => r.bloom().apply(v, (op != 6).then_some(f)),
            KERNEL_USER_ARRAY => {
                let o = some_or_return!(kernel(), -EOPNOTSUPP);
                match op {
                    1 => (o.update)(self.ty, d.cast(), k, v, f),
                    4 => (o.next)(self.ty, d.cast(), k, v).into(),
                    _ => (o.delete)(self.ty, d.cast(), k),
                }
            }
            GPU_HASH => match op {
                1 => bpftime_gpu_map_update(id, k, v, f, sys),
                4 => bpftime_gpu_map_next_key(id, k, v, sys).into(),
                _ => bpftime_gpu_map_delete(id, k, sys),
            },
            EXTENSION | PROG_ARRAY => {
                let ops = some_or_return!(ops(self), -EOPNOTSUPP);
                match op {
                    1 => ops.update.map(|fun| fun(id, k, v, f, sys)),
                    4 => ops.next.map(|fun| fun(id, k, v, sys).into()),
                    _ => ops.delete.map(|fun| fun(id, k, sys)),
                }
                .unwrap_or(-EOPNOTSUPP)
            }
            _ => -EOPNOTSUPP,
        }
    }
}
#[export_name = "bpftime_map_storage"]
pub extern "C" fn storage_ptr(fd: i32) -> Ptr {
    unsafe {
        map(fd)
            .filter(|m| m.plan.backend != GPU_HASH || m.plan.bytes != 0)
            .map_or(null_mut(), Slab::data)
    }
}
#[export_name = "bpftime_map_lock"]
pub unsafe extern "C" fn lock_at(fd: i32, index: usize) -> *const ShmLock {
    map(fd)
        .and_then(|m| m.locks().get(index))
        .map_or(null_mut(), core::ptr::from_ref)
}
pub unsafe fn retain(fd: i32) -> Ptr {
    map(fd).map_or(null_mut(), |m| {
        m.refs.fetch_add(1, AcqRel);
        m.base()
    })
}
pub unsafe fn release(p: Ptr) {
    if segment::bounds(p as u64, size_of::<Slab>() as u64) {
        release_map(&*p.cast())
    }
}
pub(crate) unsafe fn stack_map(fd: i32) -> Option<StackTraceMap> {
    map(fd)
        .filter(|m| m.plan.ty == STACK_TRACE)
        .map(|m| m.trace())
}
pub(crate) unsafe fn ring_view(fd: i32) -> RingView {
    let m = some_or_return!(
        map(fd).filter(|m| m.plan.ty == RINGBUF),
        core::mem::zeroed()
    );
    let page = (m.plan.bytes / 2) - m.plan.entries as usize;
    let p = m.data();
    RingView {
        data: p.add(2 * page),
        tail: p.cast(),
        head: p.add(page).cast(),
        cap: m.plan.entries,
    }
}
#[export_name = "bpftime_maps_create"]
pub unsafe extern "C" fn create(fd: i32, name: Name, attr: MapAttr) -> i32 {
    return_if!(name_bytes(name).len() >= 40, -sys::ENAMETOOLONG);
    HandlerInit {
        name,
        payload: (&raw const attr).cast(),
        slot: fd,
        ..HandlerInit::new(1)
    }
    .install(fd)
}
#[export_name = "bpftime_map_get_info"]
pub unsafe extern "C" fn info(fd: i32, attr: *mut MapAttr, name: *mut Name, ty: *mut i32) -> i32 {
    let h = some_or_return!(get(fd, 1), -sys::ENOENT as i32);
    write_out(attr, h.attr);
    write_out(name, h.label());
    write_out(ty, h.ty);
    0
}
#[export_name = "bpftime_map_value_size_from_syscall"]
pub unsafe extern "C" fn value_size(fd: i32) -> u32 {
    let p = &some_or_return!(map(fd), 0).plan;
    let threads = match p.backend {
        GPU_HASH => match bpftime_gpu_map_thread_count(fd) {
            0 => get(fd, 1).map_or(0, |h| h.attr.gpu_thread_count),
            count => count,
        },
        _ => 0,
    };
    dispatch::value_size(p.ty, p.size, p.ncpu, threads)
}
#[export_name = "bpftime_get_array_map_raw_data"]
pub unsafe extern "C" fn array_data(fd: i32) -> Ptr {
    map(fd)
        .filter(|m| m.plan.backend == ARRAY && m.plan.bytes != 0)
        .map_or(null_mut(), Slab::data)
}
#[export_name = "bpftime_map_lookup_elem_with_origin"]
pub unsafe extern "C" fn lookup(fd: i32, k: Key, sys: bool) -> Key {
    map(fd).map_or(null_mut(), |m| m.plan.lookup(fd, m, k, sys, null_mut()))
}
pub(crate) unsafe fn map_lookup_percpu(fd: i32, k: Key, cpu: u32) -> Ptr {
    map(fd).map_or(null_mut(), |m| map_cpu(&m.plan, m.data(), k, cpu))
}
#[cfg_attr(native_tests, export_name = "bpftime_map_apply")]
pub unsafe extern "C" fn apply(fd: i32, op: u32, k: Key, v: Ptr, flags: u64, sys: bool) -> i64 {
    map(fd).map_or(-sys::ENOENT, |m| {
        m.plan.apply((fd, m), op, k, v, flags, sys)
    })
}
#[export_name = "bpftime_map_update_elem_with_origin"]
pub unsafe extern "C" fn update(fd: i32, k: Key, v: Key, f: u64, sys: bool) -> i64 {
    map::apply(fd, 1, k, v.cast_mut(), f, sys)
}
#[export_name = "bpftime_map_delete_elem_with_origin"]
pub unsafe extern "C" fn delete(fd: i32, k: Key, sys: bool) -> i64 {
    map::apply(fd, 2, k, null_mut(), 0, sys)
}
pub unsafe fn refs(fd: i32) -> u32 {
    map(fd).map_or(0, |m| m.refs.load(Acquire))
}
pub unsafe fn lookup_checked(fd: i32, k: Key) -> Result<Key, i32> {
    let m = map(fd).ok_or(-sys::ENOENT as i32)?;
    let mut err = 0;
    let ptr = m.plan.lookup(fd, m, k, true, &mut err);
    if ptr.is_null() {
        Err(if err < 0 { err } else { -sys::ENOENT as i32 })
    } else {
        Ok(ptr)
    }
}
