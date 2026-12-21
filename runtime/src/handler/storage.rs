// SPDX-License-Identifier: MIT
//! ABI views exist only for one call. The caller supplies the backing of the
//! validated plan, mapped for the entire operation, and valid key/value spans.
use super::*;
use crate::map::dispatch::*;
use crate::sys::EOPNOTSUPP;

type Ptr = *mut u8;
type Key = *const u8;
#[repr(C)]
#[derive(Clone, Copy)]
struct Ops {
    alloc: Option<unsafe extern "C" fn(i32, Name, MapAttr) -> i32>,
    free: Option<unsafe extern "C" fn(i32)>,
    lookup: Option<unsafe extern "C" fn(i32, Key, bool) -> Ptr>,
    update: Option<unsafe extern "C" fn(i32, Key, Key, u64, bool) -> i64>,
    delete: Option<unsafe extern "C" fn(i32, Key, bool) -> i64>,
    next: Option<unsafe extern "C" fn(i32, Key, Ptr, bool) -> i32>,
}
// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [Ops; MAP_TYPE_MAX as usize] = [Ops {
    alloc: None,
    free: None,
    lookup: None,
    update: None,
    delete: None,
    next: None,
}; MAP_TYPE_MAX as usize];
unsafe fn slot(ty: i32) -> *mut Ops {
    (&raw mut OPS).cast::<Ops>().add(ty as usize)
}
pub(super) unsafe fn register(ty: i32, ptr: Key) -> i32 {
    if !(0..MAP_TYPE_MAX).contains(&ty) || ptr.is_null() {
        return -1;
    }
    slot(ty).write(ptr.cast::<Ops>().read());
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
    unsafe fn data(&self) -> Ptr {
        self.base().add(self.offset)
    }
    unsafe fn queue(&self) -> QueueStackMap {
        QueueStackMap {
            data: self.data(),
            is_stack: (self.plan.ty == STACK).into(),
            max_entries: self.plan.entries,
            value_size: self.plan.size,
            state: (&raw const self.state).cast_mut(),
        }
    }
    unsafe fn trace(&self) -> StackTraceMap {
        let p = &self.plan;
        StackTraceMap {
            slots: self.data().cast(),
            ..stack_trace::trace_plan(p.key, p.size, p.entries)
        }
    }
    unsafe fn bloom(&self) -> BloomFilter {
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
unsafe fn ops(p: &MapPlan) -> Option<&'static Ops> {
    match p.backend {
        GPU_HASH => GPU.load(Acquire).cast::<Ops>().as_ref(),

        EXTENSION | PROG_ARRAY if (0..MAP_TYPE_MAX).contains(&p.ty) => slot(p.ty).as_ref(),
        _ => None,
    }
}
pub(super) unsafe fn create(h: &mut Handler, fd: i32, a: &HandlerInit) -> Result<(), i32> {
    if a.payload.is_null() {
        let old = get(a.id, 1).ok_or(-sys::EBADF)?;
        h.attr = old.attr;
        h.name = old.name;
        h.ty = old.ty;
        let slab = old.slab().ok_or(-sys::EBADF)?;
        if !matches!(slab.plan.backend, GPU_HASH | EXTENSION | KERNEL_USER_ARRAY) {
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
    let mut plan = dispatch::plan(
        a.ty,
        a.key_size,
        a.value_size,
        a.max_ents,
        a.flags,
        a.map_extra,
        page,
    );
    plan.id = fd;
    let n = plan.entries;
    let locks = match plan.backend {
        HASH => hash::next_pow2(n as usize).clamp(1, 64),
        LPM_TRIE | QUEUE | RINGBUF | GPU_HASH => 1,
        _ => 0,
    };
    plan.bytes = match plan.backend {
        e if e < 0 => return Err(e),
        LPM_TRIE => lpm_trie::required_bytes(plan.key, plan.size, n),
        STACK_TRACE => {
            stack_trace::layout(n, plan.size / 8)
                .ok_or(-EINVAL as i32)?
                .2
        }
        KERNEL_USER_ARRAY => (kernel().ok_or(-EOPNOTSUPP as i32)?.size)(a),
        RINGBUF => 2 * (page + n as usize),
        BLOOM_FILTER => (bloom_filter::bits_needed(n, plan.hashes.into()) / 8) as usize,
        EXTENSION if !(*bpftime_config()).allow_non_buildin_map_types => {
            return Err(-EOPNOTSUPP as i32)
        }
        _ => plan.bytes,
    };
    let align = if plan.backend == RINGBUF { page } else { 8 };
    let offset = sys::align_up(size_of::<Slab>() + locks * size_of::<ShmLock>(), align)
        .ok_or(-sys::ENOMEM as i32)?;
    h.len = offset.checked_add(plan.bytes).ok_or(-sys::ENOMEM as i32)?;
    let mem = segment::allocate(h.len, page).ok_or(-sys::ENOMEM as i32)?;
    h.offset = mem as usize - segment::base() as usize;
    let m = &mut *mem.cast::<Slab>();
    m.refs.store(1, Release);
    m.offset = offset;
    m.locks = locks;
    m.plan = plan;
    for l in m.locks() {
        if !l.init() {
            segment::deallocate(mem);
            return Err(-sys::ENOMEM as i32);
        }
    }
    let d = m.data();
    let rc = match plan.backend {
        HASH | ARRAY => {
            bpftime_rs_map_init_data(&plan, d);
            0
        }
        LPM_TRIE => bpftime_runtime_rs_lpm_init(d, plan.bytes, plan.key, plan.size, n) as i32,
        BLOOM_FILTER => {
            if a.flags & 64 == 0 {
                m.seed = sys::bloom_seed()
            }
            0
        }
        KERNEL_USER_ARRAY => {
            (kernel().ok_or(-EOPNOTSUPP as i32)?.init)(fd, a, d.cast());
            0
        }
        EXTENSION | GPU_HASH => ops(&plan).and_then(|o| o.alloc).map_or(
            if plan.backend == EXTENSION {
                0
            } else {
                -EOPNOTSUPP as i32
            },
            |f| f(fd, h.name.as_ptr(), a),
        ),
        _ => 0,
    };
    if rc < 0 {
        for l in m.locks() {
            l.destroy()
        }
        segment::deallocate(mem);
        return Err(rc);
    }
    Ok(())
}
impl Handler {
    unsafe fn slab(&self) -> Option<&Slab> {
        let p = self.data().cast::<Slab>();
        if self.len < size_of::<Slab>() || !p.is_aligned() {
            return None;
        }
        p.as_ref()
    }
}
pub(super) unsafe fn drop_map(h: &Handler) {
    if let Some(m) = h.slab() {
        release_map(m)
    }
}
unsafe fn release_map(m: &Slab) {
    if m.refs.fetch_sub(1, AcqRel) == 1 {
        if m.plan.backend == KERNEL_USER_ARRAY {
            if let Some(k) = kernel() {
                (k.drop)(m.plan.ty, m.data().cast())
            }
        }
        if let Some(f) = ops(&m.plan).and_then(|o| o.free) {
            f(m.plan.id)
        }
        for l in m.locks() {
            l.destroy()
        }
        segment::deallocate(m.base());
    }
}
unsafe fn map(fd: i32) -> Option<&'static Slab> {
    get(fd, 1)?.slab()
}
impl MapPlan {
    #[inline(always)]
    pub(super) unsafe fn lookup(&self, d: Ptr, r: &Slab, k: Key, sys: bool, err: *mut i32) -> Ptr {
        let id = self.id;
        match self.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => {
                let shape = (self.array_kind as u32, self.size, self.entries, self.slots);
                let cpu = if sys { -1 } else { i32::MIN };
                array_lookup(d, shape, k, cpu, || &raw mut (*tls()).scratch, err)
            }
            Ok(HASH) => {
                bpftime_rs_hash_lookup_ptr(d, k, null_mut(), (self.slots == 0 && self.lru).into())
            }
            Ok(PERCPU_HASH) => {
                self.cpu_lookup(d, k, platform::my_sched_getcpu() as u32, self.slots, err)
            }
            Ok(HASH_OF_MAPS) => {
                let mut inner = 0i32;
                let out = core::ptr::from_mut(&mut inner).cast();
                if bpftime_rs_hash_lookup_ptr(d, k, out, 0).is_null() || inner == 0 {
                    return null_mut();
                }
                if !sys {
                    return inner as usize as Ptr;
                }
                let slot = &raw mut (*tls()).scratch;
                slot.write(inner);
                slot.cast()
            }
            Ok(LPM_TRIE) => {
                let mut e = 0;
                let v = bpftime_runtime_rs_lpm_lookup(d, k, &mut e);
                if !err.is_null() {
                    err.write(e)
                }
                v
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
            Ok(GPU_HASH | EXTENSION) => ops(self)
                .and_then(|o| o.lookup)
                .map_or_else(|| fail(err, -EOPNOTSUPP), |f| f(id, k, sys)),
            _ => fail(err, -EOPNOTSUPP),
        }
    }
    #[inline(always)]
    pub(super) unsafe fn apply(
        &self,
        (d, r): (Ptr, &Slab),
        op: u32,
        k: Key,
        v: Ptr,
        f: u64,
        sys: bool,
    ) -> i64 {
        let id = self.id;
        let kind = self.array_kind.into();
        let action = match self.route(op, sys, !v.is_null()) {
            Ok(a) => a,
            Err(rc) => return rc,
        };
        match action {
            ARRAY if op == 1 => {
                let shape = (kind, self.size, self.entries, self.ncpu, self.slots);
                array_update(d, shape, k, v, f, if sys { -1 } else { i32::MIN })
            }
            ARRAY if op == 4 => array::next_key(self.entries, k, v),
            ARRAY => array::delete(d, kind, self.entries, k),
            HASH if op == 4 => hash::next_key(d, k, v) as i64,
            HASH => {
                let slice = match self.hash_slice(op, sys, f) {
                    Ok(slice) => slice,
                    Err(rc) => return rc,
                };
                let locks = r.locks();
                if op != 1 {
                    return hash::erase(d, locks, sys, k, v, slice.2);
                }
                hash::update(d, locks, sys, k, v, slice.0, (slice.1, slice.2))
            }
            LPM_TRIE => {
                let pool = d;
                if op == 4 {
                    return bpftime_runtime_rs_lpm_next_key(pool, k, v) as i64;
                }
                r.locks().get_unchecked(0).with_lock(true, sys, move || {
                    if op == 1 {
                        bpftime_runtime_rs_lpm_update(pool, k, v, f)
                    } else {
                        bpftime_runtime_rs_lpm_delete(pool, k)
                    }
                })
            }
            STACK_TRACE => {
                let h = &mut r.trace();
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
            BLOOM_FILTER => {
                let h = &mut r.bloom();
                if op == 6 {
                    bpftime_rs_bloom_peek(h, v)
                } else {
                    bpftime_rs_bloom_push(h, v, f)
                }
            }
            KERNEL_USER_ARRAY => {
                let Some(o) = kernel() else {
                    return -EOPNOTSUPP;
                };
                match op {
                    1 => (o.update)(self.ty, d.cast(), k, v, f),
                    4 => (o.next)(self.ty, d.cast(), k, v).into(),
                    _ => (o.delete)(self.ty, d.cast(), k),
                }
            }
            GPU_HASH | EXTENSION | PROG_ARRAY => {
                let Some(ops) = ops(self) else {
                    return -EOPNOTSUPP;
                };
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
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_storage(fd: i32) -> Ptr {
    map(fd).map_or(null_mut(), |m| m.data())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_lock(fd: i32, index: usize) -> *const ShmLock {
    map(fd)
        .and_then(|m| m.locks().get(index))
        .map_or(null_mut(), core::ptr::from_ref)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_retain(fd: i32) -> Ptr {
    map(fd).map_or(null_mut(), |m| {
        m.refs.fetch_add(1, AcqRel);
        m.base()
    })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_release(p: Ptr) {
    if segment::bounds(p as u64, size_of::<Slab>() as u64) {
        release_map(&*p.cast())
    }
}
pub(crate) unsafe fn stack_map(fd: i32, out: *mut StackTraceMap) -> bool {
    if let Some(m) = map(fd).filter(|m| m.plan.ty == STACK_TRACE) {
        out.write(m.trace());
        true
    } else {
        false
    }
}
pub(crate) unsafe fn ring_view(fd: i32) -> RingView {
    let Some(m) = map(fd).filter(|m| m.plan.ty == RINGBUF) else {
        return core::mem::zeroed();
    };
    let page = (m.plan.bytes / 2) - m.plan.entries as usize;
    let p = m.data();
    RingView {
        data: p.add(2 * page),
        tail: p.cast(),
        head: p.add(page).cast(),
        cap: m.plan.entries,
        lock: m.locks().as_ptr(),
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32 {
    bpftime_rs_add_map(null_mut(), fd, name, (&raw const attr).cast())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_get_info(
    fd: i32,
    attr: *mut MapAttr,
    name: *mut Name,
    ty: *mut i32,
) -> i32 {
    let Some(h) = get(fd, 1) else {
        return -sys::ENOENT as i32;
    };
    if !attr.is_null() {
        *attr = h.attr
    }
    if !name.is_null() {
        *name = h.label()
    }
    if !ty.is_null() {
        *ty = h.ty
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_value_size_from_syscall(fd: i32) -> u32 {
    map(fd).map_or(0, |m| {
        dispatch::value_size(
            m.plan.ty,
            m.plan.size,
            m.plan.ncpu,
            get(fd, 1).map_or(0, |h| h.attr.gpu_thread_count),
        )
    })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_array_map_raw_data(fd: i32) -> Ptr {
    map(fd)
        .filter(|m| m.plan.backend == ARRAY && m.plan.bytes != 0)
        .map_or(null_mut(), |m| m.data())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_lookup_elem_with_origin(fd: i32, k: Key, sys: bool) -> Key {
    map(fd).map_or(null_mut(), |m| {
        m.plan.lookup(m.data(), m, k, sys, null_mut())
    })
}
pub(crate) unsafe fn map_lookup_percpu(fd: i32, k: Key, cpu: u32) -> Ptr {
    map(fd).map_or(null_mut(), |m| {
        bpftime_rs_map_cpu(&m.plan, m.data(), k, cpu)
    })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_apply(
    fd: i32,
    op: u32,
    k: Key,
    v: Ptr,
    flags: u64,
    sys: bool,
) -> i64 {
    map(fd).map_or(-sys::ENOENT, |m| {
        m.plan.apply((m.data(), m), op, k, v, flags, sys)
    })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_lookup_and_delete_elem(fd: i32, k: Key, v: Ptr) -> i64 {
    bpftime_map_apply(fd, 3, k, v, 0, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_get_next_key(fd: i32, k: Key, v: Ptr) -> i32 {
    bpftime_map_apply(fd, 4, k, v, 0, true) as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_update_elem_with_origin(
    fd: i32,
    k: Key,
    v: Key,
    f: u64,
    sys: bool,
) -> i64 {
    bpftime_map_apply(fd, 1, k, v.cast_mut(), f, sys)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_delete_elem_with_origin(fd: i32, k: Key, sys: bool) -> i64 {
    bpftime_map_apply(fd, 2, k, null_mut(), 0, sys)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_map_refs(fd: i32) -> u32 {
    map(fd).map_or(0, |m| m.refs.load(Acquire))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_lookup(fd: i32, k: Key, err: *mut i32) -> Key {
    map(fd).map_or_else(
        || fail(err, -sys::ENOENT),
        |m| m.plan.lookup(m.data(), m, k, true, err),
    )
}
