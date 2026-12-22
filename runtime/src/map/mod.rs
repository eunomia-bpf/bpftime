use crate::*;
mod ring;
pub(crate) mod storage;
pub use ring::*;
pub use storage::*;
pub(crate) mod array;
pub(crate) mod bloom_filter;
pub(crate) mod dispatch;
pub(crate) mod hash;
pub(crate) mod lpm_trie;
pub(crate) mod perf;
pub(crate) mod queue;
pub(crate) mod ringbuf;
pub(crate) mod stack_trace;

#[cfg(all(test, target_os = "linux"))]
#[path = "../../test/maps.rs"]
mod tests;
record!(QueueStackMap {
    is_stack: u8, value_size: u32, max_entries: u32, data: *mut u8, state: *mut u64,
});
record!(BloomFilter {
    value_size: u32, nr_hashes: u32, seed: u32, bit_mask: u32, algo: u8, bits: *mut u8,
});
record!(StackTraceMap {
    max_entries: u32, max_stack_entries: u32, pool_size: u32, stride: u32, slots: *mut u64,
}, Default);

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct MapPlan {
    pub(crate) ty: i32,
    pub(crate) id: i32,
    pub(crate) key: u32,
    pub(crate) size: u32,
    pub(crate) entries: u32,
    pub(crate) flags: u64,
    pub(crate) bytes: usize,
    pub(crate) backend: i32,
    pub(crate) ncpu: u32,
    pub(crate) slots: u32,
    pub(crate) lru: bool,
    pub(crate) array_kind: u8,
    pub(crate) hashes: u8,
    pub(crate) non_linux_libbpf: bool,
}
unsafe fn map_init_data(p: &MapPlan, data: *mut u8) {
    if p.backend == dispatch::HASH {
        hash::init(data, p);
    } else {
        let fd = matches!(p.array_kind, 2 | 3);
        data.write_bytes(if fd { 255 } else { 0 }, p.bytes);
    }
}
unsafe fn map_cpu(p: &MapPlan, data: *mut u8, key: *const u8, cpu: u32) -> *mut u8 {
    return_if!(cpu >= p.ncpu, null_mut());
    match p.backend {
        dispatch::ARRAY => {
            let shape = (array::stride(p.size), p.entries, p.slots);
            array::lookup(data, shape, index(key), cpu as i32).unwrap_or(null_mut())
        }
        dispatch::HASH => p.cpu_lookup(data, key, cpu, p.ncpu, null_mut()),
        _ => null_mut(),
    }
}
// Key and value memory is valid for this call only. Keys may be unaligned.
unsafe fn index(key: *const u8) -> Option<u32> {
    (!key.is_null()).then(|| sys::read_key(key))
}
#[inline]
unsafe fn copy_value(src: *const u8, n: usize) -> impl FnOnce(*mut u8) {
    move |dst| match n {
        8 => src.copy_to_nonoverlapping(dst, 8),
        4 => src.copy_to_nonoverlapping(dst, 4),
        _ => src.copy_to_nonoverlapping(dst, n),
    }
}
fn resolve_cpu(cpu: i32) -> i32 {
    return_if!(cpu == i32::MIN, platform::my_sched_getcpu());
    cpu
}
#[inline(always)]
pub(crate) unsafe fn array_lookup(
    p: &MapPlan,
    data: *mut u8,
    key: *const u8,
    cpu: i32,
    err: *mut i32,
) -> *mut u8 {
    let (kind, size, entries, slots) = (u32::from(p.array_kind), p.size, p.entries, p.slots);
    match kind {
        0 => array::lookup(data, (size as usize, entries, 1), index(key), 0).unwrap_or(null_mut()),
        1 => {
            let (cpu, err) = if cpu == -1 {
                (0, null_mut())
            } else {
                (resolve_cpu(cpu), err)
            };
            array::lookup(data, (array::stride(size), entries, slots), index(key), cpu)
                .unwrap_or_else(|rc| fail(err, rc))
        }
        _ => {
            let s = if kind == 4 && cpu != -1 {
                null_mut()
            } else {
                scratch()
            };
            array::fd_lookup(data, kind, entries, key, s, err)
        }
    }
}
impl MapPlan {
    unsafe fn cpu_lookup(
        &self,
        d: *mut u8,
        k: *const u8,
        cpu: u32,
        limit: u32,
        err: *mut i32,
    ) -> *mut u8 {
        return_if!(d.is_null() || k.is_null(), fail(err, -sys::ENOENT));
        return_if!(cpu >= limit, fail(err, -EINVAL));
        let base = hash::lookup(d, k, null_mut(), true);
        return_if!(base.is_null(), fail(err, -sys::ENOENT));
        // Map creation checked the full slot count and stride product.
        base.wrapping_add(cpu as usize * array::stride(self.size))
    }
}
#[inline(always)]
pub(crate) unsafe fn array_update(
    p: &MapPlan,
    d: *mut u8,
    k: *const u8,
    v: *const u8,
    f: u64,
    cpu: i32,
) -> i64 {
    let (kind, size, n, cpus, slots) =
        (u32::from(p.array_kind), p.size, p.entries, p.ncpu, p.slots);
    let dst = if v.is_null() { null_mut() } else { d };
    let (shape, cpu, bytes) = match kind {
        1 => {
            let stride = array::stride(size);
            let (c, bytes) = if cpu == -1 {
                return_if!(k.is_null() || cpus > slots, -EINVAL);
                let bytes = some_or_return!(stride.checked_mul(cpus as usize), -sys::E2BIG);
                (0, bytes)
            } else {
                (resolve_cpu(cpu), size as usize)
            };
            ((stride, n, slots), Some(c), bytes)
        }
        2 | 3 => return array::fd_update(d, kind, n, k, v),
        4 if cpu == i32::MIN || f != 0 => return -EINVAL,
        _ => ((size as usize, n, 1), None, size as usize),
    };
    array::update(dst, shape, index(k), cpu, f, copy_value(v, bytes))
}
#[export_name = "bpftime_maps_dup"]
pub unsafe extern "C" fn duplicate(old: i32, new: i32) -> i32 {
    return_if!(old == new && new >= 0, -EINVAL as i32);
    return_if!(!is_map(old), -sys::EBADF);
    HandlerInit::alias(old, new).install(new)
}
pub fn kind(fd: i32) -> i32 {
    unsafe { get(fd, 1).map_or(-1, |h| h.ty) }
}
pub fn kernel_type(ty: i32) -> i32 {
    if ty == 1504 {
        2
    } else {
        ty
    }
}
static KERNEL: AtomicPtr<KernelHooks> = AtomicPtr::new(null_mut());
pub fn install_kernel_hooks(hooks: &'static KernelHooks) {
    KERNEL.store(core::ptr::from_ref(hooks).cast_mut(), Release)
}
pub struct KernelHooks {
    pub size: unsafe fn(MapAttr) -> usize,
    pub init: unsafe fn(i32, MapAttr, Ptr),
    pub drop: unsafe fn(i32, Ptr),
    pub lookup: unsafe fn(i32, Ptr, *const u8) -> *mut u8,
    pub update: unsafe fn(i32, Ptr, *const u8, *const u8, u64) -> i64,
    pub delete: unsafe fn(i32, Ptr, *const u8) -> i64,
    pub next: unsafe fn(i32, Ptr, *const u8, *mut u8) -> i32,
    pub output: unsafe fn(Ptr, *const u8, usize) -> i64,
    pub run: unsafe fn(i32, Ptr, usize, *mut u64) -> i64,
    pub after_fork: unsafe fn(),
}
pub(crate) unsafe fn kernel() -> Option<&'static KernelHooks> {
    KERNEL.load(Acquire).as_ref()
}
pub unsafe fn shared_perf_event_output(fd: i32, data: *const u8, len: usize) -> i32 {
    return_if!(kind(fd) != 1004, -EINVAL as i32);
    kernel().map_or(-sys::ENOTSUP as i32, |k| {
        (k.output)(map::storage_ptr(fd).cast(), data, len) as i32
    })
}
pub(crate) unsafe fn kernel_run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    kernel().map_or(-sys::ENOTSUP, |k| (k.run)(fd, ctx, len, out))
}
