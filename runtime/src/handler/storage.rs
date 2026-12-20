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
    // Opaque allocator slot. Only the C++ segment owner calls it.
    alloc: *const c_void,
    free: Option<unsafe extern "C" fn(i32)>,
    lookup: Option<unsafe extern "C" fn(i32, Key, bool) -> Ptr>,
    update: Option<unsafe extern "C" fn(i32, Key, Key, u64, bool) -> i64>,
    delete: Option<unsafe extern "C" fn(i32, Key, bool) -> i64>,
    next: Option<unsafe extern "C" fn(i32, Key, Ptr, bool) -> i32>,
}
extern "C" {
    fn bpftime_gpu_map_free(id: i32);
    pub(super) fn bpftime_host_detach(ctx: Ptr, refs: Ptr);
    fn bpftime_host_extensions_enabled() -> bool;
    fn bpftime_host_kernel_lookup(ty: i32, raw: Ptr, k: Key) -> Ptr;
    fn bpftime_host_kernel_update(ty: i32, raw: Ptr, k: Key, v: Key, f: u64) -> i64;
    fn bpftime_host_kernel_delete(ty: i32, raw: Ptr, k: Key) -> i64;
    fn bpftime_host_kernel_next(ty: i32, raw: Ptr, k: Key, v: Ptr) -> i32;
    fn bpftime_gpu_map_lookup(id: i32, k: Key, sys: bool) -> Ptr;
    fn bpftime_gpu_map_update(id: i32, k: Key, v: Key, f: u64, sys: bool) -> i64;
    fn bpftime_gpu_map_delete(id: i32, k: Key, sys: bool) -> i64;
    fn bpftime_gpu_map_next_key(id: i32, k: Key, v: Ptr, sys: bool) -> i32;
    pub(super) fn bpftime_gpu_map_thread_count(id: i32) -> u64;
    fn bpftime_host_trace_view(raw: Ptr) -> StackTraceMap;
    fn bpftime_host_queue_view(raw: Ptr, stack: bool) -> QueueStackMap;
    fn bpftime_host_bloom_view(raw: Ptr) -> BloomFilter;
    fn bpftime_host_pool(raw: Ptr) -> Ptr;
    fn bpftime_host_fd_slot() -> *mut i32;
    fn bpftime_bump_async_prog_array_gen();
    fn bpftime_host_hash_locks(raw: Ptr) -> *const ShmLock;
    fn bpftime_host_queue_lock(raw: Ptr) -> *const ShmLock;
    fn bpftime_host_trie_lock(raw: Ptr) -> *const ShmLock;
    fn bpftime_host_array(b: Ptr) -> i32;
    fn bpftime_host_hash(b: Ptr) -> i32;
    fn bpftime_host_queue(b: Ptr) -> i32;
    fn bpftime_host_bloom(b: Ptr) -> i32;
    fn bpftime_host_trace(b: Ptr) -> i32;
    fn bpftime_host_trie(b: Ptr) -> i32;
    fn bpftime_host_ring(b: Ptr) -> i32;
    fn bpftime_host_kernel(b: Ptr) -> i32;
    fn bpftime_host_gpu(b: Ptr) -> i32;
    fn bpftime_host_extension(b: Ptr, ops: *const Ops) -> i32;
}
// Registration copies the callbacks before use. Never retain a caller's table.
static mut OPS: [Ops; MAP_TYPE_MAX as usize] = [Ops {
    alloc: core::ptr::null(),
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
pub(super) unsafe fn bind(ctx: Ptr, plan: &MapPlan, free: bool) -> i32 {
    let (ty, id) = (plan.ty, plan.id);
    match plan.backend {
        err if err < 0 => err,
        ARRAY => bpftime_host_array(ctx),
        HASH => bpftime_host_hash(ctx),
        QUEUE => bpftime_host_queue(ctx),
        STACK_TRACE => bpftime_host_trace(ctx),
        BLOOM_FILTER => bpftime_host_bloom(ctx),
        LPM_TRIE => bpftime_host_trie(ctx),
        RINGBUF => bpftime_host_ring(ctx),
        KERNEL_USER_ARRAY => bpftime_host_kernel(ctx),
        GPU_HASH if free => {
            bpftime_gpu_map_free(id);
            0
        }
        GPU_HASH => bpftime_host_gpu(ctx),
        EXTENSION if free => {
            if let Some(f) = (*slot(ty)).free {
                f(id)
            }
            0
        }
        EXTENSION if !bpftime_host_extensions_enabled() => -EOPNOTSUPP as i32,
        EXTENSION if !(*slot(ty)).alloc.is_null() => bpftime_host_extension(ctx, slot(ty)),
        _ => 0,
    }
}
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
const NATIVE: Option<BpfSyscall> = {
    extern "C" {
        fn bpftime_raw_bpf_syscall(cmd: i64, attr: Ptr, size: usize) -> i64;
    }
    Some(bpftime_raw_bpf_syscall)
};
#[cfg(not(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
)))]
const NATIVE: Option<BpfSyscall> = None;

impl MapPlan {
    #[inline(always)]
    pub(super) unsafe fn lookup(&self, d: Ptr, r: Ptr, k: Key, sys: bool, err: *mut i32) -> Ptr {
        let id = self.id;
        match self.route(0, sys, false) {
            Err(rc) => fail(err, rc),
            Ok(ARRAY) => {
                let shape = (self.array_kind as u32, self.size, self.entries, self.slots);
                let cpu = if sys { -1 } else { i32::MIN };
                let host = (Some(bpftime_is_prog_fd as _), NATIVE);
                array_lookup(d, shape, k, cpu, || bpftime_host_fd_slot(), err, host)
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
                let slot = bpftime_host_fd_slot();
                slot.write(inner);
                slot.cast()
            }
            Ok(LPM_TRIE) => {
                let mut e = 0;
                let v = bpftime_runtime_rs_lpm_lookup(bpftime_host_pool(r), k, &mut e);
                if !err.is_null() {
                    err.write(e)
                }
                v
            }
            Ok(QUEUE) => {
                let mut v = null_mut();
                (*bpftime_host_queue_lock(r)).with_lock(true, sys, || {
                    let mut h = bpftime_host_queue_view(r, self.ty == STACK);
                    v = queue::lookup(&mut h);
                    0
                });
                v
            }
            Ok(STACK_TRACE) if !k.is_null() => {
                stack_trace::lookup(&bpftime_host_trace_view(r), sys::read_key(k)).cast()
            }
            Ok(KERNEL_USER_ARRAY) => bpftime_host_kernel_lookup(self.ty, r, k),
            Ok(GPU_HASH) => bpftime_gpu_map_lookup(id, k, sys),
            Ok(STACK_TRACE) => null_mut(),
            Ok(EXTENSION) => (*slot(self.ty))
                .lookup
                .map_or_else(|| fail(err, -EOPNOTSUPP), |f| f(id, k, sys)),
            _ => fail(err, -EOPNOTSUPP),
        }
    }
    #[inline(always)]
    pub(super) unsafe fn apply(
        &self,
        (d, r): (Ptr, Ptr),
        op: u32,
        k: Key,
        v: Ptr,
        f: u64,
        sys: bool,
    ) -> i64 {
        let id = self.id;
        let ty = self.ty;
        let kind = self.array_kind.into();
        let notify: ProgArrayNotify = Some(bpftime_bump_async_prog_array_gen);
        let action = match self.route(op, sys, !v.is_null()) {
            Ok(a) => a,
            Err(rc) => return rc,
        };
        match action {
            ARRAY if op == 1 => {
                let host = (Some(bpftime_is_prog_fd as _), notify, NATIVE);
                let shape = (kind, self.size, self.entries, self.ncpu, self.slots);
                array_update(d, shape, k, v, f, if sys { -1 } else { i32::MIN }, host)
            }
            ARRAY if op == 4 => array::next_key(self.entries, k, v),
            ARRAY => array::delete(d, kind, self.entries, k, notify),
            HASH if op == 4 => hash::next_key(d, k, v) as i64,
            HASH => {
                let slice = match self.hash_slice(op, sys, f) {
                    Ok(slice) => slice,
                    Err(rc) => return rc,
                };
                let locks = &*bpftime_host_hash_locks(r).cast();
                if op != 1 {
                    return hash::erase(d, locks, sys, k, v, slice.2);
                }
                hash::update(d, locks, sys, k, v, slice.0, (slice.1, slice.2))
            }
            LPM_TRIE => {
                let pool = bpftime_host_pool(r);
                if op == 4 {
                    return bpftime_runtime_rs_lpm_next_key(pool, k, v) as i64;
                }
                (*bpftime_host_trie_lock(r)).with_lock(true, sys, move || {
                    if op == 1 {
                        bpftime_runtime_rs_lpm_update(pool, k, v, f)
                    } else {
                        bpftime_runtime_rs_lpm_delete(pool, k)
                    }
                })
            }
            STACK_TRACE => {
                let h = &mut bpftime_host_trace_view(r);
                if op == 4 {
                    stack_trace::next_key(h, k.cast(), v.cast())
                } else if k.is_null() {
                    -EINVAL
                } else {
                    stack_trace::remove(h, sys::read_key(k), v.cast())
                }
            }
            QUEUE => (*bpftime_host_queue_lock(r)).with_lock(true, sys, move || {
                let h = &mut bpftime_host_queue_view(r, ty == STACK);
                if op == 1 || op == 5 {
                    queue::push(h, if op == 5 { k } else { v }, f)
                } else {
                    queue::read(h, v, (op != 6).into())
                }
            }),
            BLOOM_FILTER => {
                let h = &mut bpftime_host_bloom_view(r);
                if op == 6 {
                    bpftime_rs_bloom_peek(h, v)
                } else {
                    bpftime_rs_bloom_push(h, if op == 5 { k } else { v }, f)
                }
            }
            KERNEL_USER_ARRAY if op == 1 => bpftime_host_kernel_update(ty, r, k, v, f),
            KERNEL_USER_ARRAY if op == 4 => bpftime_host_kernel_next(ty, r, k, v).into(),
            KERNEL_USER_ARRAY => bpftime_host_kernel_delete(ty, r, k),
            GPU_HASH if op == 1 => bpftime_gpu_map_update(id, k, v, f, sys),
            GPU_HASH if op == 4 => bpftime_gpu_map_next_key(id, k, v, sys).into(),
            GPU_HASH => bpftime_gpu_map_delete(id, k, sys),
            EXTENSION | PROG_ARRAY => {
                let ops = *slot(ty);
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
