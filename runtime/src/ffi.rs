// SPDX-License-Identifier: MIT
//! C ABI boundary, including compatibility shims for existing map callers.
use crate::logger;
use crate::map::lpm_trie::Header as Trie;
use crate::prog::audit::{self, Insn};
use crate::prog::ufunc;
use crate::shm::lock::{self, ShmLock, ShmLockGuard};
use crate::shm::ring::{Ring, Wrap};
use crate::shm::{self, handler_manager, pid_set, segment, session};
use crate::sys;
use crate::sys::platform;
use crate::sys::{fail, load32, load64, store32, store64, xchg32, EINVAL};
use crate::{
    map::{
        array, bloom_filter, dispatch, hash, lpm_trie, perf, queue,
        ringbuf::{self, BUSY, DISCARD, HEADER},
        stack_trace,
    },
    prog::helpers::{self, algorithms},
};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::{copy, copy_nonoverlapping, null_mut};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

#[repr(C)]
pub struct AttachRegistry {
    pub(crate) len: AtomicU32,
    pub(crate) types: [AtomicU32; 64],
    pub(crate) backends: [AtomicU32; 64],
}

#[path = "attach/owner.rs"]
mod owner;
pub(crate) use owner::*;
#[repr(C)]
pub struct BootstrapConfig {
    pub(crate) global_shm_name: [c_char; 256],
    pub(crate) allow_process: [c_char; 1024],
    pub(crate) deny_process: [c_char; 1024],
    pub(crate) log_output: [c_char; 1024],
    pub(crate) host_procfs: [c_char; 1024],
    pub(crate) system_analysis_tpbase_offset: u64,
    pub(crate) has_system_analysis_tpbase_offset: bool,
    pub(crate) has_log_output: bool,
    pub(crate) enable_agent_ipc: bool,
    pub(crate) go_seccomp: bool,
    pub(crate) invalid_process_filter: bool,
}

#[repr(C)]
pub struct RuntimeConfig {
    pub(crate) probe_read_window_bytes: u32,
    pub(crate) probe_read_lookbehind_bytes: u32,
    pub(crate) debug: bool,
    pub(crate) jit_enabled: bool,
    pub(crate) enable_kernel_helper_group: bool,
    pub(crate) enable_ufunc_helper_group: bool,
    pub(crate) enable_shm_maps_helper_group: bool,
    pub(crate) verifier_mode: u32,
    pub(crate) allow_non_buildin_map_types: bool,
    pub(crate) enable_frida_fuzzy_backtracer: bool,
    pub(crate) shm_memory_size: i32,
    pub(crate) max_fd_count: usize,
    pub(crate) logger_output_path: [c_char; 1024],
    pub(crate) vm_name: [c_char; 128],
    pub(crate) enable_gpu_gdrcopy: bool,
    pub(crate) gpu_gdrcopy_max_per_key_bytes: u64,
    pub(crate) map_gpu_thread_count: u64,
    pub(crate) has_map_gpu_thread_count: bool,
    pub(crate) async_tail_call_rules: [c_char; 256],
    pub(crate) async_tail_call_queue_size: u32,
    pub(crate) async_tail_call_stack_size: u32,
}

// Consume each value before the next getenv. As in C, callers must keep
// the environment stable during startup/reload.
pub(crate) fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    extern "C" {
        fn getenv(name: *const c_char) -> *const c_char;
    }
    let p = unsafe { getenv(key.as_ptr()) };
    read((!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() }))
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bootstrap_config(config: *mut BootstrapConfig) {
    if let Some(config) = config.as_mut() {
        crate::config::bootstrap(config)
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_config_defaults(
    vm: *const c_char,
    log: *const c_char,
) -> RuntimeConfig {
    let vm = if vm.is_null() {
        &[][..]
    } else {
        CStr::from_ptr(vm).to_bytes()
    };
    let log = if log.is_null() {
        &[][..]
    } else {
        CStr::from_ptr(log).to_bytes()
    };
    crate::config::defaults(vm, log)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_config_from_env(config: *mut RuntimeConfig) {
    if let Some(config) = config.as_mut() {
        crate::config::apply(config)
    }
}

#[repr(C)]
pub struct QueueStackMap {
    pub(crate) is_stack: u8,
    pub(crate) value_size: u32,
    pub(crate) max_entries: u32,
    pub(crate) data: *mut u8,
    pub(crate) state: *mut u64,
}
#[repr(C)]
pub struct BloomFilter {
    pub(crate) value_size: u32,
    pub(crate) nr_hashes: u32,
    pub(crate) seed: u32,
    pub(crate) bit_mask: u32,
    pub(crate) algo: u8,
    pub(crate) bits: *mut u8,
}
#[repr(C)]
#[derive(Default)]
pub struct StackTraceMap {
    pub(crate) max_entries: u32,
    pub(crate) max_stack_entries: u32,
    pub(crate) pool_size: u32,
    pub(crate) stride: u32,
    pub(crate) slots: *mut u64,
}

// compiler_builtins in the staticlib keeps a weak DW.ref to the EH
// personality routine. The crate is built with panic = "abort", so unwinding
// never runs; define the symbol locally to keep the C++ link self-contained
// (no libstd/libunwind dependency on the runtime link line).
// A standalone Rust executable supplies the real personality through std.
#[cfg(not(test))]
extern "C" fn abort_personality() {}
#[cfg(all(not(test), not(target_vendor = "apple")))]
core::arch::global_asm!(".weak rust_eh_personality", ".set rust_eh_personality, {}", sym abort_personality);
#[cfg(all(not(test), target_vendor = "apple"))]
core::arch::global_asm!(".globl _rust_eh_personality", ".weak_definition _rust_eh_personality", ".set _rust_eh_personality, {}", sym abort_personality);

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct MapPlan {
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

#[no_mangle]
pub extern "C" fn bpftime_rs_map_is_gpu(t: i32) -> bool {
    dispatch::is_gpu(t)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_register_map_ops(ty: i32, ops: *const u8) -> i32 {
    storage::register(ty, ops)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_fixed_plan(
    key: u32,
    size: u32,
    entries: u32,
    kind: i32,
    lru: bool,
    ncpu: u32,
    slots: u32,
) -> MapPlan {
    let backend = if kind < 0 {
        dispatch::HASH
    } else {
        dispatch::ARRAY
    };
    MapPlan {
        backend,
        ty: backend,
        key,
        size,
        entries,
        array_kind: kind.max(0) as u8,
        lru,
        ncpu,
        slots: slots.max(ncpu),
        ..MapPlan::default()
    }
    .layout()
}

#[no_mangle]
pub extern "C" fn bpftime_rs_ring_words(n: u32, page: usize) -> usize {
    (2 * (page + n as usize)).div_ceil(8)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_trace_plan(key: u32, size: u32, n: u32) -> StackTraceMap {
    stack_trace::trace_plan(key, size, n)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_init(
    n: u32,
    hashes: u32,
    seed: *mut u32,
    mask: *mut u32,
) -> usize {
    let bits = bloom_filter::bits_needed(n, hashes);
    seed.write(sys::bloom_seed());
    mask.write((bits - 1) as u32);
    (bits / 8) as usize
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_map_init_data(plan: *const MapPlan, data: *mut u8) {
    let p = &*plan;
    if p.backend == dispatch::HASH {
        hash::init(data, p);
    } else {
        let fd = matches!(p.array_kind, 2 | 3);
        data.write_bytes(if fd { 255 } else { 0 }, p.bytes);
    }
}
#[path = "shm/async_ring.rs"]
mod async_ring;
#[path = "handler/storage.rs"]
mod storage;
#[path = "handler/table.rs"]
mod table;
pub(crate) use async_ring::*;
pub(crate) use storage::*;
pub(crate) use table::*;
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_map_cpu(
    plan: *const MapPlan,
    data: *mut u8,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    let p = &*plan;
    if cpu >= p.ncpu {
        return null_mut();
    }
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
// Compatibility entry points for existing map consumers.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_array_lookup(
    data: *mut u8,
    size: usize,
    n: u32,
    key: *const u8,
) -> *mut u8 {
    array::lookup(data, (size, n, 1), index(key), 0).unwrap_or(null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_array_update(
    data: *mut u8,
    size: usize,
    n: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    let dst = if value.is_null() { null_mut() } else { data };
    let copy = copy_value(value, size);
    array::update(dst, (size, n, 1), index(key), None, flags, copy)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_percpu_lookup(
    data: *mut u8,
    stride: usize,
    entries: u32,
    slots: u32,
    key: *const u8,
    cpu: i32,
    err: *mut i32,
) -> *mut u8 {
    array::lookup(data, (stride, entries, slots), index(key), cpu)
        .unwrap_or_else(|rc| fail(err, rc))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_percpu_update(
    data: *mut u8,
    step: usize,
    n: u32,
    cpus: u32,
    key: *const u8,
    value: *const u8,
    size: usize,
    f: u64,
    cpu: i32,
) -> i64 {
    let dst = if value.is_null() { null_mut() } else { data };
    let copy = copy_value(value, size);
    array::update(dst, (step, n, cpus), index(key), Some(cpu), f, copy)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_push(
    h: *mut BloomFilter,
    value: *const u8,
    flags: u64,
) -> i64 {
    bloom_filter::access(h.as_ref(), flags, |m| m.apply(value, true))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 {
    bloom_filter::access(h.as_ref(), 0, |m| m.apply(value, false))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 {
    stack_trace::hash_frames(count, frames.is_null(), |i| frames.add(i).read_unaligned())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_fill(
    h: *mut StackTraceMap,
    frames: *const u64,
    count: usize,
    reuse: u8,
    fast: u8,
) -> i64 {
    let map = stack_trace::valid(h.as_ref());
    let flags = (reuse, fast);
    map.map_or(-EINVAL, |m| stack_trace::fill(m, frames, count, flags))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 {
    stack_trace::valid(h.as_ref()).map_or(null_mut(), |m| stack_trace::lookup(m, key))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_remove(
    h: *mut StackTraceMap,
    key: u32,
    out: *mut u64,
) -> i64 {
    stack_trace::valid(h.as_ref()).map_or(-EINVAL, |m| stack_trace::remove(m, key, out))
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_lpm_required_bytes(
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> usize {
    lpm_trie::required_bytes(key_size, value_size, max_entries)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_init(
    base: *mut u8,
    buffer_len: usize,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> i64 {
    let len = if base.is_null() { 0 } else { buffer_len };
    let shape = (key_size, value_size, max_entries);
    lpm_trie::init(shape, len, |h| base.cast::<Trie>().write(h))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_lookup(
    base: *mut u8,
    key: *const u8,
    err_out: *mut i32,
) -> *mut u8 {
    let entry = lpm_trie::checked_key(Trie::at(base), sys::read_key(key));
    let miss = || fail(err_out, -EINVAL);
    entry.map_or_else(miss, |(h, p)| h.lookup(key, p, err_out))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_update(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    let entry = lpm_trie::checked_key(Trie::at(base), sys::read_key(key));
    entry.map_or(-EINVAL, |(h, p)| h.update(key, p, value, flags))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_delete(base: *mut u8, key: *const u8) -> i64 {
    let entry = lpm_trie::checked_key(Trie::at(base), sys::read_key(key));
    entry.map_or(-EINVAL, |(h, p)| h.delete(key, p))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_next_key(
    base: *mut u8,
    key: *const u8,
    out_key: *mut u8,
) -> i32 {
    let trie = Trie::at(base).filter(|_| !out_key.is_null());
    lpm_trie::first(trie, key.is_null(), |h| h.first_key(out_key))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 {
    lpm_trie::entry_count(Trie::at(base.cast_mut()))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_count(base: *mut u8) -> u64 {
    hash::count(base.cast::<hash::Map>().as_ref())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_lookup_ptr(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    mark_used: u32,
) -> *mut u8 {
    let map = base.cast::<hash::Map>().as_ref();
    hash::lookup(map, |m| m.find(key, value_out, mark_used))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_hash(key: *const u8, key_size: usize) -> u64 {
    hash::hash(key_size, |n| hash::read(key, n))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_percpu_lookup_bounded(
    data: *mut u8,
    stride: usize,
    entries: u32,
    slots: u32,
    cpu_limit: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    if cpu >= cpu_limit {
        return null_mut();
    }
    bpftime_runtime_rs_percpu_lookup(data, stride, entries, slots, key, cpu as i32, null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_percpu_update_userspace(
    data: *mut u8,
    stride: usize,
    entries: u32,
    slots: u32,
    ncpu: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    // Userspace replaces just the real CPUs, never the private vCPU tail.
    if key.is_null() || ncpu > slots {
        return -sys::EINVAL;
    }
    let Some(bytes) = stride.checked_mul(ncpu as usize) else {
        return -sys::E2BIG;
    };
    bpftime_runtime_rs_percpu_update(data, stride, entries, slots, key, value, bytes, flags, 0)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_slot(data: *mut u8, entries: u32, index: i64) -> *mut i32 {
    array::i32_slot(data, entries, index)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    sys::store_i32(slot, value)
}

fn resolve_cpu(cpu: i32) -> i32 {
    if cpu == i32::MIN {
        platform::my_sched_getcpu()
    } else {
        cpu
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_array_elem_lookup(
    data: *mut u8,
    kind: u32,
    size: u32,
    entries: u32,
    _ncpu: u32,
    slots: u32,
    key: *const u8,
    cpu: i32,
    fd_scratch: *mut i32,
    err: *mut i32,
) -> *mut u8 {
    let shape = (kind, size, entries, slots);
    array_lookup(data, shape, key, cpu, || fd_scratch, err)
}
#[inline(always)]
unsafe fn array_lookup(
    data: *mut u8,
    (kind, size, entries, slots): (u32, u32, u32, u32),
    key: *const u8,
    cpu: i32,
    scratch: impl FnOnce() -> *mut i32,
    err: *mut i32,
) -> *mut u8 {
    match kind {
        0 => bpftime_runtime_rs_array_lookup(data, size as usize, entries, key),
        1 => {
            let (c, e) = if cpu == -1 {
                (0, null_mut())
            } else {
                (resolve_cpu(cpu), err)
            };
            bpftime_runtime_rs_percpu_lookup(data, array::stride(size), entries, slots, key, c, e)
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
        if d.is_null() || k.is_null() {
            return fail(err, -sys::ENOENT);
        }
        if cpu >= limit {
            return fail(err, -EINVAL);
        }
        let base = bpftime_rs_hash_lookup_ptr(d, k, null_mut(), 1);
        if base.is_null() {
            return fail(err, -sys::ENOENT);
        }
        // Map creation checked the full slot count and stride product.
        base.wrapping_add(cpu as usize * array::stride(self.size))
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_array_elem_lookup_userspace(
    data: *mut u8,
    kind: u32,
    size: u32,
    entries: u32,
    _ncpu: u32,
    slots: u32,
    key: *const u8,
) -> *mut u8 {
    let s = array::stride(size);
    match kind {
        1 => bpftime_runtime_rs_percpu_lookup(data, s, entries, slots, key, 0, null_mut()),
        4 => {
            let p = array::i32_slot(data, entries, sys::read_key(key) as i64);
            if p.is_null() || p.read_unaligned() == 0 {
                null_mut()
            } else {
                p.cast()
            }
        }
        _ => bpftime_runtime_rs_array_lookup(data, size as usize, entries, key),
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_array_elem_update(
    data: *mut u8,
    kind: u32,
    size: u32,
    entries: u32,
    ncpu: u32,
    slots: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
    cpu: i32,
) -> i64 {
    let shape = (kind, size, entries, ncpu, slots);
    array_update(data, shape, key, value, flags, cpu)
}
#[inline(always)]
unsafe fn array_update(
    d: *mut u8,
    (kind, size, n, cpus, slots): (u32, u32, u32, u32, u32),
    k: *const u8,
    v: *const u8,
    f: u64,
    cpu: i32,
) -> i64 {
    let s = array::stride(size);
    match kind {
        1 if cpu == -1 => bpftime_runtime_rs_percpu_update_userspace(d, s, n, slots, cpus, k, v, f),
        1 => bpftime_runtime_rs_percpu_update(
            d,
            s,
            n,
            slots,
            k,
            v,
            size as usize,
            f,
            resolve_cpu(cpu),
        ),
        2 | 3 => array::fd_update(d, kind, n, k, v),
        4 if cpu == i32::MIN || f != 0 => -EINVAL,
        _ => bpftime_runtime_rs_array_update(d, size as usize, n, k, v, f),
    }
}
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_prime(n: usize) -> usize {
    hash::next_prime(n)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_pow2(n: usize) -> usize {
    hash::next_pow2(n)
}

#[repr(C)]
pub struct StackBounds {
    pub(crate) lo: usize,
    pub(crate) hi: usize,
}

#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use helpers::identity;
    extern "C" {
        pub(super) fn __errno_location() -> *const i32;
    }

    pub(crate) unsafe fn probe_pid() -> i32 {
        if FORK_STATUS == 0 {
            CACHED_PID
        } else {
            getpid()
        }
    }

    pub(super) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        const X86: bool = cfg!(target_arch = "x86_64");
        let read = if X86 { 0 } else { 63 };
        struct File(isize);
        impl Drop for File {
            fn drop(&mut self) {
                sys::shm::close(self.0 as i32);
            }
        }
        let fd = sys::shm::open(path, 0o4000, 0); // O_NONBLOCK
        if fd < 0 {
            return None;
        }
        let file = File(fd);
        Some(move |buf: &mut [u8]| loop {
            let File(fd) = &file; // Capture the owner, not just its descriptor.
            match unsafe {
                sys::raw(
                    read,
                    [*fd as usize, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0],
                )
            } {
                n if n > 0 => return n as usize,
                -4 => continue, // EINTR
                _ => return 0,
            }
        })
    }

    pub(crate) fn proc_bytes<const N: usize>(path: &CStr) -> Option<impl Iterator<Item = u8>> {
        let mut read = proc_reader(path)?;
        let mut buf = [0; N];
        let (mut pos, mut end) = (0, 0);
        Some(core::iter::from_fn(move || {
            if pos == end {
                end = read(&mut buf);
                if end == 0 {
                    return None;
                }
                pos = 0;
            }
            pos += 1;
            buf.get(pos - 1).copied()
        }))
    }

    #[test]
    fn failed_proc_open_preserves_errno() {
        let before = unsafe { *__errno_location() };
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = unsafe { *__errno_location() };
        assert!(missing.is_none());
        assert_eq!(before, after);
    }

    pub(super) unsafe fn host_identity(cfg: *const BootstrapConfig, id: u64) -> u64 {
        if cfg.is_null() {
            return id;
        }
        let root = &*core::ptr::addr_of!((*cfg).host_procfs).cast::<[u8; 1024]>();
        CStr::from_bytes_until_nul(root)
            .ok()
            .filter(|p| !p.is_empty())
            .map_or(id, |p| identity::translate(p.to_bytes(), id))
    }

    #[no_mangle]
    pub extern "C" fn bpftime_get_current_cgroup_id(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        identity::cgroup(unsafe { FORK_STATUS } == 0)
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_get_ns_current_pid_tgid(
    _dev: u64,
    _ino: u64,
    dst: u64,
    size: u64,
    _: u64,
) -> u64 {
    // The verifier supplies a writable output buffer. An invalid size or
    // namespace clears it, including on platforms without PID namespaces.
    if dst == 0 || size > isize::MAX as u64 || dst.checked_add(size).is_none() {
        return (-sys::EINVAL) as u64;
    }
    #[cfg(target_os = "linux")]
    if size == 8 && helpers::identity::own_namespace(_dev, _ino) {
        let id = local_identity();
        (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]);
        return 0;
    }
    core::ptr::write_bytes(dst as *mut u8, 0, size as usize);
    let unsupported = cfg!(target_os = "macos") && size == 8; // Darwin EOPNOTSUPP
    -(if unsupported { 102 } else { sys::EINVAL }) as u64
}

extern "C" {
    fn clock_gettime(id: i32, time: *mut [u64; 2]) -> i32;
    fn getuid() -> u32;
    fn getgid() -> u32;
}

#[no_mangle]
pub extern "C" fn bpftime_rs_clock(id: i32) -> u64 {
    let mut ts = [0; 2];
    unsafe { clock_gettime(id, &mut ts) };
    algorithms::nanos(ts)
}
#[no_mangle]
pub extern "C" fn bpftime_ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    // CLOCK_BOOTTIME can be unavailable even on Linux.
    #[cfg(target_os = "linux")]
    if let Some(ns) = sys::helpers::optional_clock(7) {
        return ns;
    }
    bpftime_rs_clock(algorithms::MONOTONIC)
}
#[no_mangle]
pub extern "C" fn bpf_get_current_uid_gid(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    // Credentials can change after startup.
    unsafe { (u64::from(getgid()) << 32) | u64::from(getuid()) }
}
#[no_mangle]
pub extern "C" fn bpftime_get_smp_processor_id() -> u64 {
    platform::my_sched_getcpu().max(0) as u64
}

#[cold]
unsafe fn prng_seed(state: *mut u64) -> u64 {
    // Mix clock, hardware counter, TLS and stack addresses.
    #[cfg(target_arch = "x86_64")]
    let hw = core::arch::x86_64::_rdtsc();
    #[cfg(target_arch = "aarch64")]
    let hw: u64;
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("mrs {}, cntvct_el0", out(reg) hw);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let hw = 0u64;
    algorithms::seed(hw ^ state as u64, &hw as *const _ as u64)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prandom_u32(state: *mut u64) -> u64 {
    if !valid_buffer(state as u64, 8) {
        return 0;
    }
    let (next, value) = algorithms::prandom(match state.read_unaligned() {
        0 => prng_seed(state),
        s => s,
    });
    state.write_unaligned(next);
    value as u64
}
// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
#[no_mangle]
pub unsafe extern "C" fn bpftime_csum_diff(
    from: *const u8,
    from_size: i32,
    to: *const u8,
    to_size: i32,
    seed: i32,
) -> i64 {
    if (from_size | to_size) & 3 != 0 {
        return -sys::EINVAL;
    }
    let words = |p: *const u8, size: i32| {
        let n = if p.is_null() { 0 } else { size.max(0) / 2 } as usize;
        (0..n).map(move |i| p.cast::<u16>().add(i).read_unaligned())
    };
    algorithms::checksum(
        seed,
        words(from, from_size).map(|v| !v).chain(words(to, to_size)),
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    if a.is_null() || b.is_null() {
        return -sys::EINVAL;
    }
    algorithms::strncmp(size as usize, |i| (*a.add(i), *b.add(i)))
}
#[repr(C)]
pub struct ProbeWindow {
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) generation: u64,
    pub(crate) prev: usize,
    pub(crate) storage: [u8; 512],
}

#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(window: *mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let mut config = 0;
    let generation = event_generation(&mut config);
    let w = &mut *window;
    // The low bits encode window size plus one. Zero selects the defaults.
    if generation == 0 || config == 1 {
        return probe_copy(0, dst, src, size, false);
    }
    if let Some(bytes) = w.hit(generation, src, size) {
        // Hits target verifier-approved BPF stack/map buffers.
        let copy = |n| copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, n);
        match size {
            8 => copy(8),
            16 => copy(16),
            _ => copy(size),
        }
        return 0;
    }
    w.refill(generation, config, src, size, |buf, behind| {
        // Land the requested bytes through the kernel so a bad destination
        // fails the fill. Complete the snapshot only after that succeeded.
        let base = buf.as_mut_ptr() as usize;
        let end = behind + size;
        let local = [[base, behind], [dst, size], [base + end, buf.len() - end]];
        let remote = [src - behind, buf.len()];
        let got = transfer(procfs::probe_pid(), &local, remote, false);
        if got >= end {
            copy_nonoverlapping(dst as *const u8, (base + behind) as *mut u8, size);
        }
        got
    })
    .unwrap_or_else(|| probe_copy(0, dst, src, size, false))
}

unsafe fn probe_string(dst: usize, size: usize, src: usize, exact: bool, checked: bool) -> i64 {
    if dst < 4096 || !valid_buffer(dst as u64, size as u64) || synthetic(dst) {
        return -EFAULT;
    }
    // Check for NUL before crossing even the shortest synthetic window.
    let page = if synthetic(src) {
        algorithms::STUB_SIZE
    } else {
        4096
    };
    algorithms::probe_string(
        size,
        src,
        page,
        |addr, buf| {
            let to = buf.as_mut_ptr() as usize;
            if synthetic(src) {
                // The adjacent task and stack are separate objects.
                !(src < sys::task::STACK && addr >= sys::task::STACK)
                    && synthetic_read(to, buf.len(), addr, false) == 0
            } else if exact {
                probe_copy(0, to, addr, buf.len(), false) == 0
            } else {
                probe(to, buf.len(), addr, false) == 0
            }
        },
        |i, buf| {
            if checked {
                return probe_copy(0, dst + i, buf.as_ptr() as usize, buf.len(), true) == 0;
            }
            // Unchecked builds still read remote samples through the kernel.
            copy_nonoverlapping(buf.as_ptr(), (dst + i) as *mut u8, buf.len());
            true
        },
    )
}

unsafe fn probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    if dst.is_null() || src.is_null() {
        return -sys::EINVAL;
    }
    algorithms::read_str(size as usize, |i| *src.add(i), |i, b| dst.add(i).write(b))
}
// Only the caller initializing the BSS slot or a private buffer can write here.
#[cfg(target_os = "macos")]
unsafe fn read_comm(_: *mut c_char, _: usize) -> *const c_char {
    extern "C" {
        fn getprogname() -> *const c_char;
    }
    getprogname()
}
#[cfg(target_os = "linux")]
unsafe fn read_comm(path: *mut c_char, size: usize) -> *const c_char {
    let nr = if cfg!(target_arch = "x86_64") {
        267
    } else {
        78
    }; // readlinkat
    let n = sys::helpers::at(nr, c"/proc/self/exe", path as usize, size - 1) as usize;
    if n < size - 1 {
        *path.add(n) = 0;
        return path.add(algorithms::basename((0..n).map(|i| *path.add(i) as u8)));
    }
    core::ptr::null()
}
// BPF supplies readable format/argument storage and a writable destination.
// Never borrow potentially shared, unaligned argument words as a Rust slice.
unsafe fn format_output(dst: u64, size: u64, fmt: u64, data: u64, len: u64, trace: bool) -> i64 {
    let mut buf = [0u8; 1024];
    let limit = if trace {
        size.min(buf.len() as u64)
    } else {
        isize::MAX as u64
    };
    if !valid_buffer(fmt, limit) || (!trace && !valid_buffer(dst, size)) {
        return -EINVAL;
    }
    if len > 96 || !len.is_multiple_of(8) || !valid_buffer(data, len) {
        return -sys::EINVAL;
    }
    let args = (0..len / 8).map(|i| (data as *const u64).add(i as usize).read_unaligned());
    let bytes = (0..limit).map(|i| *((fmt + i) as *const u8));
    let (out, cap) = if trace {
        (buf.as_mut_ptr(), buf.len())
    } else {
        (dst as *mut u8, (size as usize).saturating_sub(1))
    };
    let mut used = 0usize;
    let emit = |b, n: usize| {
        if used < cap {
            out.add(used).write_bytes(b, n.min(cap - used));
        }
        used = used.saturating_add(n);
    };
    let string = |arg: u64, buf: &mut [u8]| {
        // Trace arguments are local even during remote sample replay.
        let p = buf.as_mut_ptr() as usize;
        let n = if trace {
            probe_string(p, buf.len(), arg as usize, true, false)
        } else {
            bpf_probe_read_str(p, buf.len(), arg, 0, 0)
        };
        (n - 1).max(0) as usize
    };
    if let Err(e) = helpers::render(bytes, args, trace, string, emit) {
        return e;
    }
    if trace {
        let Some(msg) = buf.get(..used) else {
            return -sys::ENOSPC;
        };
        bpftime_log_emit(-1, msg.as_ptr(), msg.len());
    } else if size != 0 {
        out.add(used.min(cap)).write(0);
    }
    used as i64 + i64::from(!trace)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_trace_printk(fmt: u64, size: u64, a: u64, b: u64, c: u64) -> u64 {
    format_output(0, size, fmt, [a, b, c].as_ptr() as u64, 24, true).min(0) as u64
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    format_output(0, size, fmt, data, len, true) as u64
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_snprintf(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
) -> u64 {
    format_output(dst, size, fmt, data, len, false) as u64
}

use algorithms::EFAULT;
use helpers::valid_buffer;
#[cfg(target_os = "linux")]
use sys::helpers::transfer;
use sys::helpers::{probe_copy, tls};

// Matches attach::stack_walk_data. The backend initializes the entire walk.
#[repr(C)]
struct StackWalk {
    count: usize,
    frames: [u64; 127],
}

#[repr(C)]
pub struct PerfSample {
    pub(crate) pid: i32,
    pub(crate) tid: i32,
    pub(crate) fsbase: u64,
    pub(crate) stack_rsp: usize,
    pub(crate) stack_data: *const u8,
    pub(crate) stack_len: usize,
    pub(crate) comm: *const c_char,
    pub(crate) ktime_ns: u64,
    pub(crate) has_cookie: bool,
    pub(crate) attach_cookie: u64,
    pub(crate) func_ip: u64,
}
#[repr(C)]
pub struct HelperTls {
    pub(crate) sample: *const PerfSample,
    pub(crate) host: u64,
    pub(crate) local: u64,
    pub(crate) random: u64,
    pub(crate) task: *mut u8,
    pub(crate) depth: u32,
    pub(crate) pushing: bool,
    pub(crate) cache: *mut *const u8,
    pub(crate) window: ProbeWindow,
    pub(crate) stack: StackBounds,
    pub(crate) scratch: i32,
}
extern "C" {
    fn getpid() -> i32;
}

#[no_mangle]
pub extern "C" fn bpftime_seq_write(_: u64, _: u64, _: u64) -> u64 {
    -sys::EOPNOTSUPP as u64
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_prandom_u32() -> u64 {
    bpftime_rs_prandom_u32(&raw mut (*tls()).random)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ktime_get_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    sample_clock(|| bpftime_rs_clock(algorithms::MONOTONIC))
}
#[no_mangle]
pub unsafe extern "C" fn bpf_ktime_get_coarse_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    #[cfg(target_os = "linux")]
    return sample_clock(|| sys::helpers::optional_clock(6).unwrap_or(0)); // CLOCK_MONOTONIC_COARSE
    #[cfg(target_os = "macos")]
    sample_clock(|| bpftime_rs_clock(algorithms::MONOTONIC))
}
unsafe fn sample_clock(clock: impl FnOnce() -> u64) -> u64 {
    match (*tls()).sample.as_ref() {
        Some(s) if s.ktime_ns != 0 => s.ktime_ns,
        _ => clock(),
    }
}
#[no_mangle]
pub extern "C" fn bpftime_ktime_get_tai_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    // CLOCK_TAI on Linux, CLOCK_REALTIME elsewhere.
    #[cfg(target_os = "linux")]
    return sys::helpers::optional_clock(11).unwrap_or(0);
    #[cfg(target_os = "macos")]
    bpftime_rs_clock(0)
}

pub(crate) unsafe fn local_identity() -> u64 {
    let t = tls();
    if (*t).local == 0 {
        let id = ((getpid() as u64) << 32) | sys::helpers::tid() as u64;
        if FORK_STATUS != 0 {
            return id;
        }
        (*t).local = id;
    }
    (*t).local
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_current_pid_tgid(
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    identity()
}
pub(crate) unsafe fn identity() -> u64 {
    let t = tls();
    if let Some(s) = (*t).sample.as_ref().filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    if (*t).host != 0 {
        return (*t).host;
    }
    cold_identity(t)
}
#[cold]
#[inline(never)]
unsafe fn cold_identity(t: *mut HelperTls) -> u64 {
    let id = local_identity();
    #[cfg(target_os = "linux")]
    let id = procfs::host_identity(agent_config(), id);
    if FORK_STATUS == 0 {
        (*t).host = id;
    }
    id
}
#[no_mangle]
pub extern "C" fn bpftime_get_current_task_tpbase_offset() -> i64 {
    sys::task::prepare();
    sys::task::tp_offset()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_current_task(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    sys::task::current()
}

// Only helper 35 returns an opaque kernel address. Native callers and
// helper 158 may load fields directly from the mapped task.
unsafe extern "C" fn current_task_addr(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    if sys::task::current() == 0 {
        0
    } else {
        sys::task::TASK as u64
    }
}

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
static COMM: AtomicPtr<c_char> = AtomicPtr::new(null_mut());
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    static mut PATH: [c_char; 4097] = [0; 4097];
    let path = (&raw mut PATH).cast();
    let mut name = (*tls())
        .sample
        .as_ref()
        .map_or(null_mut(), |s| s.comm.cast_mut());
    if dst.is_null() || !valid_buffer(dst as u64, size as u64) {
        return -EFAULT;
    }
    if size == 0 {
        return -EINVAL;
    }
    let mut fallback = [0u8; 32];
    if name.is_null() {
        name = COMM.load(Acquire);
    }
    if name.is_null() {
        name = match COMM.compare_exchange(null_mut(), path, Acquire, Acquire) {
            Ok(_) => {
                let p = read_comm(path, 4097).cast_mut();
                COMM.store(p, Release);
                p
            }
            Err(p) => p,
        };
    }
    if name == path {
        #[cfg(target_os = "linux")]
        {
            let n = procfs::proc_reader(c"/proc/self/comm")
                .map_or(0, |mut read| read(&mut fallback[..31]));
            name = if n == 0 {
                null_mut()
            } else {
                if let Some(b @ b'\n') = fallback.get_mut(n - 1) {
                    *b = 0
                }
                fallback.as_mut_ptr().cast()
            };
        }
        #[cfg(target_os = "macos")]
        {
            name = read_comm(fallback.as_mut_ptr().cast(), 32).cast_mut();
        }
    }
    if name.is_null() {
        dst.write_bytes(0, size);
        return -sys::ENOENT;
    }
    let n = (0..size - 1).take_while(|&i| *name.add(i) != 0).count();
    copy(name, dst, n);
    dst.add(n).write_bytes(0, size - n);
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_current_comm(dst: u64, n: u64, _: u64, _: u64, _: u64) -> u64 {
    comm(dst as *mut c_char, n as usize) as u64
}

// Outside a program or event, checked probes still have to validate an
// arbitrary native destination. In a callback the destination is a BPF
// stack/map buffer, as on a regular event-window hit.
unsafe fn check_destination() -> bool {
    checked_read() && platform::tls().entry.get().0 == 0 && !sys::helpers::active()
}

fn synthetic(src: usize) -> bool {
    sys::task::SUPPORTED && src >= 0xffff_0000_0000_0000
}

#[inline(never)]
unsafe fn synthetic_read(dst: usize, n: usize, src: usize, checked: bool) -> i64 {
    use sys::task::{tp_offset, SIZE, STACK, TASK};
    if dst < 4096 || synthetic(dst) {
        return -EFAULT;
    }
    let mut stub;
    let data = if helpers::contains(TASK, SIZE, src, n) && !(*tls()).task.is_null() {
        (*tls()).task.add(src - TASK).cast_const()
    } else if helpers::contains(STACK, SIZE, src, n) {
        // Never written. Keep the zero source in BSS for checked native copies.
        static mut ZERO: [u8; SIZE] = [0; SIZE];
        (&raw const ZERO).cast()
    } else if let Some((offset, bytes)) = algorithms::tp_stub(src, tp_offset() as u32) {
        if n > algorithms::STUB_SIZE - offset {
            return -EFAULT;
        }
        stub = [0u8; algorithms::STUB_SIZE];
        stub[..8].copy_from_slice(&bytes);
        stub.as_ptr().add(offset)
    } else {
        return -EFAULT;
    };
    if checked {
        return probe_copy(0, dst, data as usize, n, false);
    }
    copy(data, dst as *mut u8, n);
    0
}

fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}
unsafe fn probe(dst: usize, n: usize, src: usize, _task: bool) -> i64 {
    if n == 0 {
        return 0;
    }
    if !valid_buffer(dst as u64, n as u64) || !valid_buffer(src as u64, n as u64) {
        return -EFAULT;
    }
    if synthetic(src) {
        return synthetic_read(dst, n, src, check_destination());
    }
    #[cfg(target_os = "linux")]
    let (pid, src) = {
        let t = tls();
        match (*t).sample.as_ref() {
            Some(_)
                if _task
                    && !(*t).task.is_null()
                    && helpers::contains((*t).task as usize, sys::task::SIZE, src, n) =>
            {
                (0, src)
            }
            Some(s) if s.pid > 0 => {
                if !s.stack_data.is_null() && helpers::contains(s.stack_rsp, s.stack_len, src, n) {
                    (0, s.stack_data as usize + (src - s.stack_rsp))
                } else {
                    (s.pid, src)
                }
            }
            _ if checked_read() && sys::helpers::active() => {
                return probe_window(&raw mut (*t).window, dst, src, n)
            }
            _ => (0, src),
        }
    };
    #[cfg(target_os = "macos")]
    let pid = 0;
    if checked_read() || pid != 0 {
        return probe_copy(pid, dst, src, n, false);
    }
    copy(src as *const u8, dst as *mut u8, n);
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_probe_read(
    dst: usize,
    n: isize,
    src: usize,
    _: u64,
    _: u64,
) -> i64 {
    probe(dst, n as usize, src, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_probe_write_user(
    dst: usize,
    src: usize,
    n: isize,
    _: u64,
    _: u64,
) -> i64 {
    let t = tls();
    if !(*t).sample.is_null() {
        return -sys::EPERM;
    }
    (*t).window.len = 0;
    (*t).window.generation = 0;
    if n == 0 {
        return 0;
    }
    if n < 0 || dst == 0 || src == 0 || synthetic(dst) || synthetic(src) {
        return -EFAULT;
    }
    if matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0")) {
        copy(src as *const u8, dst as *mut u8, n as usize);
        return 0;
    }
    probe_copy(0, dst, src, n as usize, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    if n == 0 {
        return 0;
    }
    if synthetic(src as usize) {
        return probe_string(dst, n, src as usize, false, check_destination());
    }
    let sample = (*tls()).sample.as_ref();
    if !checked_read() && sample.is_none_or(|s| s.pid <= 0) {
        return probe_read_str(dst as *mut u8, n as u64, src as *const u8);
    }
    let exact = sample.is_none() && !sys::helpers::active();
    probe_string(dst, n, src as usize, exact, checked_read())
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_tail_call(ctx: u64, array: u64, index: u64) -> i64 {
    sys::tail::run(ctx, algorithms::map_fd(array), index as i32)
}

unsafe fn callback(ip: bool) -> u64 {
    let mut signal = false;
    let value = callback_value(ip, &mut signal);
    match (*tls()).sample.as_ref() {
        Some(s) if !signal && ip && s.func_ip != 0 => s.func_ip,
        Some(s) if !signal && !ip && s.has_cookie => s.attach_cookie,
        _ => value,
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_func_ip(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    callback(true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_attach_cookie(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    callback(false)
}
unsafe extern "C" fn set_retval(v: u64) -> u64 {
    override_value(0, v)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    if flags & 256 == 0 {
        return -sys::ENOTSUP;
    }
    let mut walk = core::mem::MaybeUninit::uninit();
    let n = walk_stack(walk.as_mut_ptr());
    if n < 0 {
        return n as i64;
    }
    let mut h = core::mem::MaybeUninit::uninit();
    if !stack_map(algorithms::map_fd(map), h.as_mut_ptr()) {
        return -EINVAL;
    }
    let skip = (flags as usize & 255).min(n as usize);
    bpftime_rs_stacktrace_fill(
        h.as_mut_ptr(),
        walk.assume_init_ref().frames.as_ptr().add(skip),
        n as usize - skip,
        ((flags >> 10) & 1) as u8,
        ((flags >> 9) & 1) as u8,
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_stack(
    _: u64,
    addr: u64,
    size: usize,
    flags: u64,
    _: u64,
) -> i64 {
    let dst = addr as *mut u8;
    if flags & (256 | 2048) != 256 {
        return -sys::ENOTSUP;
    }
    if !valid_buffer(dst as u64, size as u64) {
        return -EFAULT;
    }
    if !size.is_multiple_of(8) {
        dst.write_bytes(0, size);
        return -EINVAL;
    }
    let mut walk = core::mem::MaybeUninit::uninit();
    let n = walk_stack(walk.as_mut_ptr());
    if n < 0 {
        return n as i64;
    }
    let skip = flags as usize & 255;
    let len = size.min((n as usize).saturating_sub(skip) * 8);
    if len > 0 {
        copy_nonoverlapping(
            walk.assume_init_ref().frames.as_ptr().add(skip).cast(),
            dst,
            len,
        );
    }
    if len < size {
        dst.add(len).write_bytes(0, size - len);
    }
    if n > 0 && skip > n as usize {
        -EFAULT
    } else {
        len as i64
    }
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
#[no_mangle]
pub unsafe extern "C" fn bpftime_xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let Some(start) = helpers::head(data, end, lo, hi, delta) else {
        return -EINVAL;
    };
    if start < lo {
        copy(data as *const u8, lo as *mut u8, (end - data) as usize);
    }
    p.cast::<u64>().write_unaligned(start.max(lo));
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let Some(next) = helpers::tail(data, end, lo, hi, delta) else {
        return -EINVAL;
    };
    if delta > 0 {
        core::ptr::write_bytes(end as *mut u8, 0, delta as usize);
    }
    p.cast::<u64>().add(1).write_unaligned(next);
    0
}

// Backends own 183/184/186. Shared IDs also require a matching address.
fn signal_safe(id: u32, p: *const c_void) -> bool {
    match id {
        183 | 184 | 186 => true,
        173 => p == bpftime_get_func_ip as _,
        174 => p == bpftime_get_attach_cookie as _,
        58 => p == override_value as _,
        187 => p == set_retval as _,
        _ => false,
    }
}
type Address = unsafe extern "C" fn();

#[repr(C)]
pub struct HelperEntry {
    pub(crate) id: u32,
    pub(crate) name: Name,
    pub(crate) func: Address,
}

pub(crate) fn helper_entries(group: u32) -> &'static [HelperEntry] {
    macro_rules! entry {
        ($id:ident, $f:path) => {entry!($id, $id, $f)};
        ($id:ident, $name:ident, $f:path) => {
            entry!(@emit helpers::$id, concat!("bpf_",stringify!($name)), $f)
        };
        ($id:literal, $f:ident) => {entry!(@emit $id, stringify!($f), $f)};
        (@emit $id:expr, $name:expr, $f:path) => {
            HelperEntry {
                id: $id as u32,
                name: concat!($name, "\0").as_ptr().cast(),
                // Erase the signature for registration only. The VM supplies the registers.
                func: unsafe {core::mem::transmute::<*const (), Address>($f as _)},
            }
        };
    }
    const KERNEL: &[HelperEntry] = &[
        entry!(probe_read, bpftime_probe_read),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        entry!(get_numa_node_id, sys::helpers::node),
        entry!(get_smp_processor_id, bpftime_get_smp_processor_id),
        entry!(csum_diff, bpftime_csum_diff),
        entry!(xdp_adjust_head, bpftime_xdp_adjust_head),
        entry!(xdp_adjust_tail, bpftime_xdp_adjust_tail),
        entry!(probe_read_kernel, bpftime_probe_read),
        entry!(probe_read_user, bpftime_probe_read),
        entry!(ktime_get_ns, bpftime_ktime_get_ns),
        entry!(ktime_get_boot_ns, bpftime_ktime_get_boot_ns),
        entry!(ktime_get_tai_ns, bpftime_ktime_get_tai_ns),
        entry!(seq_write, bpftime_seq_write),
        entry!(snprintf, bpftime_snprintf),
        entry!(trace_printk, bpftime_trace_printk),
        entry!(trace_vprintk, bpftime_trace_vprintk),
        entry!(get_prandom_u32, bpftime_get_prandom_u32),
        entry!(get_current_pid_tgid, bpftime_get_current_pid_tgid),
        #[cfg(target_os = "linux")]
        entry!(get_current_cgroup_id, procfs::bpftime_get_current_cgroup_id),
        entry!(get_ns_current_pid_tgid, bpftime_get_ns_current_pid_tgid),
        entry!(get_current_uid_gid, bpf_get_current_uid_gid),
        entry!(get_current_task, current_task_addr),
        entry!(get_current_task_btf, bpftime_get_current_task),
        entry!(get_current_comm, bpftime_get_current_comm),
        entry!(override_return, override_value),
        entry!(strncmp, bpftime_strncmp),
        entry!(probe_write_user, bpftime_probe_write_user),
        entry!(set_retval, set_retval),
        entry!(probe_read_user_str, probe_read_str, bpf_probe_read_str),
        entry!(probe_read_kernel_str, bpf_probe_read_str),
        entry!(probe_read_str, probe_str, bpf_probe_read_str),
        entry!(get_stack, bpftime_get_stack),
        entry!(get_stackid, bpftime_get_stackid),
        entry!(ktime_get_coarse_ns, bpf_ktime_get_coarse_ns),
        entry!(ringbuf_reserve, bpf_ringbuf_reserve),
        entry!(ringbuf_submit, bpf_ringbuf_submit),
        entry!(ringbuf_discard, bpf_ringbuf_discard),
        entry!(perf_event_output, bpf_perf_event_output),
        entry!(ringbuf_output, bpf_ringbuf_output),
        entry!(ringbuf_query, bpf_ringbuf_query),
        entry!(tail_call, bpftime_tail_call),
        entry!(get_attach_cookie, bpftime_get_attach_cookie),
        entry!(get_func_ip, bpftime_get_func_ip),
    ];
    const MAPS: &[HelperEntry] = &[
        entry!(map_lookup_elem, bpftime_map_lookup_elem_helper),
        entry!(map_update_elem, bpftime_map_update_elem_helper),
        entry!(map_delete_elem, bpftime_map_delete_elem_helper),
        entry!(map_push_elem, bpftime_map_push_elem_helper),
        entry!(map_pop_elem, bpftime_map_pop_elem_helper),
        entry!(map_peek_elem, bpftime_map_peek_elem_helper),
        entry!(
            map_lookup_percpu_elem,
            bpftime_map_lookup_percpu_elem_helper
        ),
    ];
    const UFUNC: &[HelperEntry] = &[
        entry!(1001, __ebpf_call_find_ufunc_id),
        entry!(1000, __ebpf_call_ufunc_dispatcher),
    ];
    match group {
        1 => {
            sys::task::prepare();
            KERNEL
        }
        2 => MAPS,
        3 => UFUNC,
        _ => &[],
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_helpers(group: u32, count: *mut usize) -> *const HelperEntry {
    let entries = helper_entries(group);
    *count = entries.len();
    entries.as_ptr()
}

/// Consumer callback for [`bpftime_rs_ringbuf_fetch`]; negative stops draining.
type RingbufFetchCb = extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

/// `bpf_ringbuf_query()` lock-free reads; flags: 0 avail, 1 size, 2 consumer,
/// 3 producer, unknown -> 0.
#[no_mangle]
pub unsafe extern "C" fn bpftime_ringbuf_query(fd: i32, flags: u64) -> u64 {
    let r = ring_view(fd);
    if r.tail.is_null()
        || r.head.is_null()
        || !r.tail.is_aligned()
        || !r.head.is_aligned()
        || r.cap == 0
    {
        return 0;
    }
    shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags)
}

/// Whether the oldest published record is ready for a consumer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_has_data(
    data: *const u8,
    tail: *const u64,
    head: *const u64,
    max_ent: u32,
) -> u8 {
    let Some(ring) = ringbuf::ring(data, tail, head, max_ent) else {
        return 0;
    };
    let cons = load64(tail);
    let off = ring.offset(cons);
    u8::from(
        cons.is_multiple_of(8) && cons < load64(head) && load32(data.add(off).cast()) & BUSY == 0,
    )
}

/// Reserve `size` payload bytes; the caller holds the cross-process reserve
/// lock. Null on failure with a negative errno in `err_out` when non-null.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_reserve(
    data: *mut u8,
    tail: *const u64,
    head: *mut u64,
    max_ent: u32,
    size: usize,
    fd: i32,
    err_out: *mut i32,
) -> *mut u8 {
    if !err_out.is_aligned() {
        return null_mut();
    }
    let Some(ring) = ringbuf::ring(data, tail, head, max_ent) else {
        return fail(err_out, -EINVAL);
    };
    let tail = load64(tail);
    let pos = load64(head);
    if !pos.is_multiple_of(8) {
        return fail(err_out, -EINVAL);
    }
    let slot = ringbuf::record_size(size).and_then(|n| ring.reserve(pos, tail, n, Wrap::Pad));
    let slot = match slot {
        Ok(slot) => slot,
        Err(e) => return fail(err_out, e),
    };
    // Publish the BUSY header before advancing the producer position so a
    // producer killed mid-reserve leaves a recoverable ring.
    let publish = |off: usize, len| {
        let header = data.add(off).cast::<u32>();
        header.add(1).write(fd as u32);
        store32(header, len);
    };
    let mut offset = slot.offset;
    if slot.padding != 0 {
        publish(offset, (slot.padding - HEADER) as u32 | DISCARD);
        offset = 0;
    }
    publish(offset, size as u32 | BUSY);
    store64(head, slot.end);
    data.add(offset + HEADER)
}

/// Commit or discard a reserved record by clearing its BUSY header bit.
/// # Safety: `sample` came from [`bpftime_rs_ringbuf_reserve`] of this ring.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_submit(
    data: *mut u8,
    max_ent: u32,
    sample: *const u8,
    discard: u8,
) -> i32 {
    let offset = (sample as usize).saturating_sub(data as usize);
    let valid = max_ent.is_power_of_two() && (HEADER..=max_ent as usize).contains(&offset);
    if !valid || data.is_null() || !sample.cast::<u32>().is_aligned() {
        return -EINVAL as i32;
    }
    publish_record(data.add(offset - HEADER).cast(), discard);
    0
}

unsafe fn publish_record(header: *mut u32, discard: u8) {
    let len = load32(header) & !BUSY;
    xchg32(header, len | if discard != 0 { DISCARD } else { 0 });
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_fetch(
    data: *const u8,
    head: *const u64,
    tail: *mut u64,
    max_ent: u32,
    cb: Option<RingbufFetchCb>,
    ctx: *mut c_void,
) -> i32 {
    let Some((ring, callback)) = ringbuf::ring(data, tail, head, max_ent).zip(cb) else {
        return -EINVAL as i32;
    };
    let mut cons = load64(tail);
    let mut count = 0i32;
    while cons.is_multiple_of(8) && cons < load64(head) {
        let off = ring.offset(cons);
        let len = load32(data.add(off).cast());
        if len & BUSY != 0 {
            break;
        }
        let size = (len & !DISCARD) as usize;
        let n = ringbuf::record_size(size)
            .ok()
            .filter(|&n| n <= max_ent as usize - off);
        let Some(next) = n.and_then(|n| cons.checked_add(n as u64)) else {
            break;
        };
        cons = next;
        let rc = if len & DISCARD == 0 {
            count = count.saturating_add(1);
            callback(ctx, data.add(off + HEADER) as *mut c_void, size)
        } else {
            0
        };
        store64(tail, cons);
        if rc < 0 {
            return rc;
        }
    }
    count
}

extern "C" {
    #[cfg(target_os = "macos")]
    fn __error() -> *const i32;
}

#[cold]
unsafe fn host_errno() -> i32 {
    #[cfg(target_os = "linux")]
    return *procfs::__errno_location();
    #[cfg(target_os = "macos")]
    return *__error();
}

#[inline]
fn map_op(op: i32, map: u64, a: u64, b: u64, flags: u64) -> u64 {
    let fd = algorithms::map_fd(map);
    let rc = unsafe {
        match op {
            0 => bpftime_map_update_elem_with_origin(
                fd,
                a as *const u8,
                b as *const u8,
                flags,
                false,
            ),
            1 => bpftime_map_delete_elem_with_origin(fd, a as *const u8, false),
            _ => bpftime_map_apply(
                fd,
                match op {
                    2 => 5,
                    3 => 7,
                    _ => 6,
                },
                a as *const u8,
                a as *mut u8,
                flags,
                false,
            ),
        }
    };
    algorithms::map_result(rc, || unsafe { host_errno() })
}

#[no_mangle]
pub extern "C" fn bpftime_map_lookup_elem_helper(m: u64, k: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe {
        bpftime_map_lookup_elem_with_origin(algorithms::map_fd(m), k as *const u8, false) as u64
    }
}
#[no_mangle]
pub extern "C" fn bpftime_map_lookup_percpu_elem_helper(
    m: u64,
    k: u64,
    c: u64,
    _: u64,
    _: u64,
) -> u64 {
    let cpu = u32::try_from(c).unwrap_or(u32::MAX);
    unsafe { map_lookup_percpu(algorithms::map_fd(m), k as *const u8, cpu) as u64 }
}
#[no_mangle]
pub extern "C" fn bpftime_map_update_elem_helper(m: u64, k: u64, v: u64, f: u64, _: u64) -> u64 {
    map_op(0, m, k, v, f)
}
#[no_mangle]
pub extern "C" fn bpftime_map_delete_elem_helper(m: u64, k: u64, _: u64, _: u64, _: u64) -> u64 {
    map_op(1, m, k, 0, 0)
}
#[no_mangle]
pub extern "C" fn bpftime_map_push_elem_helper(m: u64, v: u64, f: u64, _: u64, _: u64) -> u64 {
    map_op(2, m, v, 0, f)
}
#[no_mangle]
pub extern "C" fn bpftime_map_pop_elem_helper(m: u64, v: u64, _: u64, _: u64, _: u64) -> u64 {
    map_op(3, m, v, 0, 0)
}
#[no_mangle]
pub extern "C" fn bpftime_map_peek_elem_helper(m: u64, v: u64, _: u64, _: u64, _: u64) -> u64 {
    map_op(4, m, v, 0, 0)
}

// The BPF helper exposes only success or -1, even for detailed runtime errors.
fn perf_output_result(rc: i32) -> u64 {
    u64::from(rc < 0).wrapping_neg()
}

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
#[no_mangle]
pub unsafe extern "C" fn bpf_perf_event_output(_: u64, m: u64, _: u64, d: u64, sz: u64) -> u64 {
    let fd = algorithms::map_fd(m);
    if !valid_buffer(d, sz) {
        return u64::MAX;
    }
    let ty = get(fd, 1).map_or(-1, |h| h.ty);
    let (data, size) = (d as *const u8, sz as usize);
    #[cfg(target_os = "linux")]
    if ty == 1004 {
        return perf_output_result(bpftime_shared_perf_event_output(fd, data, size));
    }
    if ty != 4 {
        return u64::MAX;
    }
    let cpu = bpftime_get_perf_output_cpu();
    let slot = bpftime_map_lookup_elem_with_origin(fd, (&cpu as *const i32).cast(), false)
        .cast::<core::sync::atomic::AtomicI32>();
    if slot.is_null() || !slot.is_aligned() {
        return u64::MAX;
    }
    let event = (*slot).load(core::sync::atomic::Ordering::Acquire);
    perf_output_result(bpftime_perf_event_output(event, data, size))
}

#[no_mangle]
pub unsafe extern "C" fn bpf_ringbuf_output(
    rb: u64,
    data: u64,
    size: u64,
    flags: u64,
    _: u64,
) -> u64 {
    if flags & !3 != 0 || !valid_buffer(data, size) {
        return -sys::EINVAL as u64;
    }
    let buf = bpftime_ringbuf_reserve(algorithms::map_fd(rb), size);
    if buf.is_null() {
        return u64::MAX;
    }
    if size != 0 {
        core::ptr::copy(data as *const u8, buf, size as usize);
    }
    publish_record(buf.sub(HEADER).cast(), 0);
    0
}
#[no_mangle]
pub extern "C" fn bpf_ringbuf_reserve(rb: u64, size: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { bpftime_ringbuf_reserve(algorithms::map_fd(rb), size) as u64 }
}
// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    if data < 8 || !data.is_multiple_of(8) || !in_segment(null_mut(), data - 8, 8) {
        return -sys::EINVAL as u64;
    }
    bpftime_ringbuf_submit(*((data - 4) as *const i32), data as *mut u8, discard);
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpf_ringbuf_submit(data: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    commit(data, 0)
}
#[no_mangle]
pub unsafe extern "C" fn bpf_ringbuf_discard(data: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    commit(data, 1)
}
#[no_mangle]
pub extern "C" fn bpf_ringbuf_query(rb: u64, flags: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { bpftime_ringbuf_query(algorithms::map_fd(rb), flags) }
}

// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: *const u8, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    let valid = crate::prog::instruction_bytes(p, n).is_some();
    let len = if valid { n } else { 0 };
    (0..len).map(move |i| p.cast::<Insn>().add(i).read_unaligned())
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_audit_async_insns(data: *const u8, count: usize) -> u8 {
    audit::inspect(instructions(data, count), &[], false, false).1
}

#[repr(C)]
pub struct ProgState {
    pub(crate) owner: *const u8,
    pub(crate) next: *const u8,
    pub(crate) name: *const c_char,
    pub(crate) data: *mut u8,
    pub(crate) count: usize,
    pub(crate) vm: *mut c_void,
    pub(crate) native: Native,
    pub(crate) loaded: bool,
    pub(crate) signal_ready: bool,
    pub(crate) aot: bool,
    pub(crate) fd: i32,
    pub(crate) async_bits: u8,
    pub(crate) cuda: bool,
    pub(crate) rocm: bool,
    exec_error_logged: AtomicU32,
    pub(crate) async_cache: AtomicU64,
    pub(crate) helpers: [u8; 1024],
}

type Program = *mut ProgState;
type Name = *const c_char;
type Bounds = unsafe extern "C" fn(Ptr, u64, u64) -> bool;
type Value = unsafe extern "C" fn(u64) -> u64;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
type ById = Option<unsafe extern "C" fn(u32) -> u64>;
extern "C" {
    fn ebpf_create(name: Name) -> Ptr;
    fn ebpf_get_vm_name(vm: Ptr) -> Name;
    fn ebpf_destroy(vm: Ptr);
    fn ebpf_register_data_bounds_check(vm: Ptr, check: Bounds, ctx: Ptr) -> i32;
    fn ebpf_set_lddw_helpers(vm: Ptr, fd: ById, idx: ById, val: Value, var: ById, code: ById);
    fn ebpf_register(vm: Ptr, id: u32, name: Name, func: Ptr) -> i32;
    fn ebpf_load(vm: Ptr, data: *const u8, len: u32, err: *mut *mut c_char) -> i32;
    fn ebpf_compile(vm: Ptr, err: *mut *mut c_char) -> Native;
    fn ebpf_load_aot_object(vm: Ptr, data: *const u8, len: usize) -> Native;
    fn ebpf_unload_code(vm: Ptr);
    fn ebpf_exec(vm: Ptr, ctx: Ptr, len: usize, out: *mut u64) -> i32;
}

// The nonmoving owner retains the name and private instruction copy until destruction.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prog_init(p: Program, backend: Name) {
    let p = &mut *p;
    let name = CStr::from_ptr(p.name).to_bytes();
    p.cuda &= name.starts_with(b"cuda__");
    p.rocm &= name.ends_with(b"__rocm");
    p.fd = -1;
    if p.count != 0 {
        let code = core::slice::from_raw_parts_mut(p.data.cast(), p.count);
        audit::neutralize(code, |pc| audit_message(p.name, pc as i64, 0, false));
    }
    p.vm = ebpf_create(backend);
    ebpf_register_data_bounds_check(p.vm, in_segment, null_mut());
    ebpf_set_lddw_helpers(p.vm, Some(map_ptr_by_fd), None, map_val, None, None);
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_register(p: Program, id: u32, name: Name, func: Ptr) -> i32 {
    let p = &mut *p;
    let Some(slot) = p.helpers.get_mut(id as usize) else {
        return -EINVAL as i32;
    };
    let label = if name.is_null() { c"".as_ptr() } else { name };
    let rc = ebpf_register(p.vm, id, label, func);
    if rc == 0 {
        p.signal_ready = false;
        *slot = audit::registered(signal_safe(id, func.cast()));
    }
    rc
}

#[cold]
unsafe fn program_error(p: &ProgState, fmt: &CStr, rc: i32, once: bool) {
    let Some(ring) = LOG_RING.load(Acquire).as_ref() else {
        return;
    };
    if once && p.exec_error_logged.swap(1, Ordering::Relaxed) != 0 {
        return;
    }
    log_named(ring, 4, fmt, p.name, rc as u64);
}

unsafe fn log_named(ring: &LogRing, level: i32, fmt: &CStr, name: Name, value: u64) {
    let name = name_bytes(name);
    let mut buf = [0; logger::MAX];
    let mut n = 0;
    let result = helpers::render(
        fmt.to_bytes_with_nul().iter().copied(),
        [0, value].into_iter(),
        false,
        |_, scratch| {
            let len = name.len().min(scratch.len());
            scratch
                .iter_mut()
                .zip(name)
                .for_each(|(dst, src)| *dst = *src);
            len
        },
        |byte, count| {
            for dst in buf.iter_mut().skip(n).take(count) {
                *dst = byte;
                n += 1;
            }
        },
    );
    if let (Ok(()), Some(msg)) = (result, buf.get(..n)) {
        ring.push(level, msg);
    }
}

// Return the validated instruction extent without exposing the handler layout.
#[no_mangle]
pub unsafe extern "C" fn bpftime_prog_insns(fd: i32, count: *mut usize) -> *const u8 {
    let Some(h) = get(fd, 3) else {
        return null_mut();
    };
    if count.is_null() || h.aux == 0 || h.aux.checked_mul(8) != Some(h.len) {
        return null_mut();
    }
    *count = h.aux;
    h.data()
}

// Native callers retain the private, writable instruction copy until the
// returned VM is destroyed. AOT only needs the audited bytecode, not a JIT.
#[no_mangle]
pub unsafe extern "C" fn bpftime_aot_vm(code: *mut u8, count: usize) -> Ptr {
    extern "C" fn placeholder() -> u64 {
        0
    }
    if code.is_null() || count == 0 || count > u32::MAX as usize / 8 {
        return null_mut();
    }
    let mut p: ProgState = core::mem::zeroed();
    p.name = c"bpf_main".as_ptr();
    p.data = code;
    p.count = count;
    bpftime_rs_prog_init(&mut p, c"llvm".as_ptr());
    if p.vm.is_null() {
        return null_mut();
    }
    for id in 0..1000 {
        bpftime_rs_register(&mut p, id, c"empty_helper".as_ptr(), placeholder as Ptr);
    }
    if bpftime_rs_load(&mut p, false, core::ptr::null()) < 0 {
        bpftime_rs_prog_unload(&mut p, true);
        return null_mut();
    }
    p.vm
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_run_aot(
    data: *const u8,
    size: usize,
    ctx: Ptr,
    len: usize,
    out: *mut u64,
) -> i32 {
    let mut p: ProgState = core::mem::zeroed();
    p.name = c"bpf_main".as_ptr();
    bpftime_rs_prog_init(&mut p, (*bpftime_config()).vm_name.as_ptr());
    for h in helper_entries(1).iter().chain(helper_entries(2)) {
        bpftime_rs_register(&mut p, h.id, h.name, h.func as Ptr);
    }
    let mut rc = bpftime_rs_prog_aot(&mut p, data, size);
    if rc == 0 {
        rc = bpftime_rs_exec(&p, ctx, len, out, false, core::ptr::null());
    }
    bpftime_rs_prog_unload(&mut p, true);
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prog_aot(p: Program, data: *const u8, len: usize) -> i32 {
    (*p).reset(true);
    let Some(f) = ebpf_load_aot_object((*p).vm, data, len) else {
        program_error(&*p, c"Program %s AOT load failed", -1, false);
        return -1;
    };
    (*p).native = Some(f);
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prog_unload(p: Program, destroy: bool) -> i32 {
    (*p).signal_ready = false;
    (*p).loaded = false;
    if destroy || (*p).native.is_none() {
        ebpf_unload_code((*p).vm);
    }
    if destroy {
        ebpf_destroy((*p).vm);
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_load(p: Program, signal: bool, mut backend: Name) -> i32 {
    let vm = (*p).vm;
    // Additional links must not write state visible to armed traps.
    match signal {
        true if (*p).signal_ready => return 0,
        true if !(*p).loaded => return -EINVAL as i32,
        true => backend = ebpf_get_vm_name(vm),
        false => {
            (*p).reset(false);
            (*p).loaded = false;
            let len = ((*p).count * size_of::<Insn>()) as u32;
            let rc = ebpf_load(vm, (*p).data, len, null_mut());
            if rc < 0 {
                program_error(&*p, c"Program %s load failed (%d)", rc, false);
                return rc;
            }
        }
    }
    let mut words = instructions((*p).data, (*p).count);
    let jit = (!backend.is_null()).then(|| CStr::from_ptr(backend).to_bytes());
    let device = (*p).cuda || (*p).rocm;
    let external = device || (*p).aot;
    let (pc, bits) = audit::validate(words.clone(), &(*p).helpers, signal, jit, external);
    let rejected = words.nth(pc as usize);
    if !signal {
        (*p).async_bits = bits;
        (*p).loaded = rejected.is_none();
    }
    if let Some(i) = rejected {
        audit_message((*p).name, pc, i.imm, true);
        return -(if signal { sys::ENOTSUP } else { EINVAL }) as i32;
    }
    if !signal || (*p).native.is_none() {
        (*p).native = match jit {
            Some(_) if pc >= 0 => ebpf_compile(vm, null_mut()),
            _ => None,
        };
    }
    if signal {
        (*p).signal_ready = pc >= 0 && (*p).native.is_some();
        if !(*p).signal_ready {
            program_error(
                &*p,
                c"Program %s JIT failed, trap rejected",
                -sys::ENOTSUP as i32,
                false,
            );
            return -sys::ENOTSUP as i32;
        }
    } else if jit.is_some() && (*p).native.is_none() && !device {
        audit_message((*p).name, -1, 0, false);
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_async_flags(p: *const ProgState, gen: u64) -> u8 {
    (*p).flags(gen, || chain_flags(&*p))
}
#[no_mangle]
pub extern "C" fn bpftime_rs_current_link() -> *const c_void {
    platform::tls().entry.get().2
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_exec(
    p: *const ProgState,
    ctx: Ptr,
    len: usize,
    out: *mut u64,
    signal: bool,
    link: *const c_void,
) -> i32 {
    if signal {
        if let (true, Some(f)) = ((*p).signal_ready && !out.is_null(), (*p).native) {
            *out = f(ctx, len);
            return 0;
        }
        return -sys::ENOTSUP as i32;
    }
    if out.is_null() || (*p).cuda || (*p).rocm {
        return -EINVAL as i32;
    }
    let flags = match sys::tail::generation() {
        0 => 0,
        g => bpftime_rs_async_flags(p, g),
    };
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() {
        bpftime_rs_current_link()
    } else {
        link
    };
    let rc = crate::prog::execute(
        (ctx as u64, len, link),
        flags,
        || sys::tail::offload(p, ctx, len, None, flags),
        |val| match (*p).native {
            Some(f) => {
                *val = f(ctx, len);
                0
            }
            None => ebpf_exec((*p).vm, ctx, len, val),
        },
        |val| *out = val,
    );
    if rc != 0 && (*p).exec_error_logged.load(Ordering::Relaxed) == 0 {
        program_error(&*p, c"Program %s ebpf_exec failed (%d)", rc, true);
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_set_enabled(enabled: *mut bool, value: bool) -> i32 {
    let Some(flag) = enabled.cast::<core::sync::atomic::AtomicBool>().as_ref() else {
        return -sys::EINVAL as i32;
    };
    shm::perf::set_enabled(flag, value);
    0
}

// The caller owns the producer lock and provides disjoint storage for
// the payload and ring. Ring::new checks all three ring pointers.
#[inline(always)]
unsafe fn perf_append<T>(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    capacity: usize,
    make_header: impl FnOnce(u16) -> T,
    buf: *const u8,
    size: usize,
) -> i32 {
    use core::{mem::size_of, ptr};
    let Some(ring) = Ring::new(base, tail, head, capacity) else {
        return -sys::EINVAL as i32;
    };
    if size > 0 && buf.is_null() {
        return -sys::EINVAL as i32;
    }
    let Some(len) = shm::perf::record_size::<T>(size) else {
        return -sys::E2BIG as i32;
    };
    let pos = sys::load64(head);
    let slot = match ring.reserve(pos, sys::load64(tail), len.into(), Wrap::Split) {
        Ok(slot) => slot,
        Err(e) => return e as i32,
    };
    let header = make_header(len);
    ring.write(base, pos, ptr::from_ref(&header).cast(), size_of::<T>());
    if size > 0 {
        ring.write(base, pos + size_of::<T>() as u64, buf, size);
    }
    sys::store64(head, slot.end);
    0
}

#[no_mangle]
pub extern "C" fn bpftime_rs_uprobe_offset_valid(offset: u64) -> bool {
    shm::perf::uprobe_offset_valid(offset)
}

#[repr(C)]
pub struct PerfMapping {
    pub(crate) offset: usize,
    pub(crate) len: usize,
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_mapping(
    m: *mut PerfMapping,
    manager: Ptr,
    page: usize,
    bytes: usize,
    lock: *const ShmLock,
    ready: Ptr,
    err: *mut i32,
) -> *mut u8 {
    segment::perf_mapping(m, manager, page, bytes, lock, ready.cast())
        .unwrap_or_else(|e| fail(err, e))
}

#[no_mangle]
pub extern "C" fn bpftime_rs_perf_admit(size: usize, capacity: usize) -> i32 {
    shm::perf::admit(size, capacity)
}

// The platform header uses __u64, which need not be the C++ uint64_t typedef.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_has_data(head: *const u8, tail: *const u8) -> bool {
    !head.is_null()
        && !tail.is_null()
        && shm::perf::has_data(sys::atom64(head.cast()), sys::atom64(tail.cast()))
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_output(
    head: *mut u8,
    tail: *const u8,
    base: *mut u8,
    capacity: usize,
    lost: *mut u64,
    locked: bool,
    buf: *const u8,
    size: usize,
) -> i32 {
    if lost.is_null() {
        return -sys::EINVAL as i32;
    }
    let (head, tail) = (head.cast(), tail.cast());
    shm::perf::output(
        sys::atom64(lost),
        locked,
        |n| {
            let header = |len| perf::lost(len, n);
            perf_append(head, tail, base, capacity, header, core::ptr::null(), 0)
        },
        || perf_append(head, tail, base, capacity, perf::sample, buf, size),
    )
}

#[test]
fn perf_event_admission() {
    let mut enabled = false;
    let set = bpftime_rs_perf_set_enabled;
    unsafe {
        assert_eq!(set(core::ptr::null_mut(), true), -sys::EINVAL as i32);
        for value in [true, false] {
            assert_eq!(set(&mut enabled, value), 0);
            assert_eq!(enabled, value);
        }
    }
    assert_eq!(shm::perf::admit(usize::MAX, 0), -sys::E2BIG as i32);
}

#[test]
fn split_sample_preserves_slack_and_wraps_the_raw_size() {
    let mut data = [0u8; 32];
    let (mut head, tail) = (24, 24);
    let buf = [1, 2, 3, 4];
    let base = data.as_mut_ptr();
    let mut append =
        || unsafe { perf_append(&mut head, &tail, base, 32, perf::sample, buf.as_ptr(), 4) };
    assert_eq!(append(), 0);
    assert_eq!(append(), -sys::ENOSPC as i32);
    assert_eq!(head, 40);
    assert_eq!(data[24..28], perf::PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(data[..4], 4u32.to_ne_bytes());
    assert_eq!(data[4..8], buf);

    // A full ring keeps both the pending loss and the new drop.
    let mut lost = 1;
    let rc = unsafe {
        bpftime_rs_perf_ring_output(
            (&raw mut head).cast(),
            (&raw const tail).cast(),
            base,
            32,
            &mut lost,
            true,
            buf.as_ptr(),
            4,
        )
    };
    assert_eq!((rc, lost, head), (0, 2, 40));
}

// The caller supplies capacity initialized, lock-free atomic int32 slots.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_pid_update(
    table: *const u8,
    capacity: usize,
    pid: i32,
    insert: bool,
) -> bool {
    use core::sync::atomic::AtomicI32;
    let slots = table.cast::<AtomicI32>();
    if slots.is_null()
        || !slots.is_aligned()
        || capacity > isize::MAX as usize / size_of::<AtomicI32>()
        || pid <= 0
    {
        return false;
    }
    let slots = core::slice::from_raw_parts(slots, capacity);
    if insert {
        pid_set::add(slots, pid)
    } else {
        pid_set::remove(slots, pid)
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_is_free(
    table: *const u32,
    capacity: u32,
    fd: i32,
) -> bool {
    handler_manager::is_free(sys::slots(table, capacity), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_is_allocated(
    table: *const u32,
    capacity: u32,
    fd: i32,
) -> i32 {
    handler_manager::is_allocated(sys::slots(table, capacity), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_next_live(
    table: *const u32,
    capacity: u32,
    start: i32,
) -> i32 {
    if start as u32 >= capacity {
        return -1;
    }
    handler_manager::next_live(sys::slots(table, capacity), start as usize)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_find_free(
    table: *const u32,
    capacity: u32,
) -> i32 {
    handler_manager::find_free(sys::slots(table, capacity))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_prepare(
    table: *mut u32,
    capacity: u32,
    fd: i32,
    replacing: bool,
) -> u32 {
    handler_manager::prepare(sys::slots(table, capacity), fd, replacing)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_finish(
    table: *mut u32,
    capacity: u32,
    fd: i32,
    ticket: u32,
    install: bool,
) -> bool {
    handler_manager::finish(sys::slots(table, capacity), fd, ticket, install)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_installed(
    table: *mut u32,
    capacity: u32,
    fd: i32,
) -> bool {
    handler_manager::installed(sys::slots(table, capacity), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_claim_reset(
    table: *mut u32,
    capacity: u32,
    fd: i32,
) -> bool {
    handler_manager::claim_reset(sys::slots(table, capacity), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_claim_live(
    table: *mut u32,
    capacity: u32,
    fd: i32,
) -> bool {
    handler_manager::claim_live(sys::slots(table, capacity), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_publish(
    table: *mut u32,
    capacity: u32,
    fd: i32,
    ticket: u32,
) -> bool {
    handler_manager::publish(sys::slots(table, capacity), fd, ticket)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_handler_table_clear(table: *mut u32, capacity: u32, fd: i32) {
    handler_manager::clear(sys::slots(table, capacity), fd);
}

#[no_mangle]
pub extern "C" fn bpftime_possible_cpus() -> i32 {
    platform::bpftime_possible_cpus()
}
#[no_mangle]
pub extern "C" fn bpftime_get_current_cpu() -> i32 {
    platform::current_cpu(platform::tls())
}
#[no_mangle]
pub extern "C" fn my_sched_getcpu() -> i32 {
    platform::my_sched_getcpu()
}
#[no_mangle]
pub extern "C" fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = platform::tls();
    let b = t.cpu.get();
    if (0..n).contains(&b) {
        return b;
    }
    match platform::current_cpu(t) {
        c if (0..n).contains(&c) => c,
        _ => b.max(0) % n,
    }
}
#[no_mangle]
pub extern "C" fn bpftime_vcpu_slot_count() -> i32 {
    platform::bpftime_vcpu_slot_count()
}
#[no_mangle]
pub extern "C" fn bpftime_claim_or_get_async_slot() -> i32 {
    let t = platform::tls();
    if t.slot.get() >= 0 || t.cpu.get() != platform::LAZY_UNSET {
        return t.slot.get();
    }
    t.claim(platform::LAZY_UNSET)
}
unsafe fn matching_rules(name: Name, index: i32) -> impl Iterator<Item = (usize, u8)> {
    let mut n = 0;
    let rules = async_rules(&mut n);
    (0..(n as usize).min(platform::TC_HITS)).filter_map(move |i| {
        let rule = rules.add(i).read();
        rule.matches(name_bytes(name), index)
            .then_some((i, rule.nth))
    })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_trigger(name: Name, index: i32) -> bool {
    let t = platform::tls();
    let mut trigger = false;
    for (i, nth) in matching_rules(name, index) {
        t.dirty.set(true);
        let hit = t.hits.as_ptr().cast::<u8>().add(i);
        *hit = (*hit).saturating_add(1);
        trigger |= *hit >= nth;
    }
    trigger
}
#[no_mangle]
pub extern "C" fn bpftime_enter_bpf_exec(prefer_async_slot: bool) -> bool {
    platform::tls().enter(prefer_async_slot)
}
#[no_mangle]
pub extern "C" fn bpftime_leave_bpf_exec() {
    platform::tls().leave()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_vcpu_override_enter(vcpu: i32, cpu: *mut i32, leased: *mut bool) {
    let t = platform::tls();
    if !cpu.is_null() {
        *cpu = t.cpu.get();
    }
    if !leased.is_null() {
        *leased = t.leased.get();
    }
    if vcpu >= 0 {
        t.cpu.set(vcpu);
        t.leased.set(false);
    }
}
#[no_mangle]
pub extern "C" fn bpftime_vcpu_override_leave(cpu: i32, leased: bool) {
    let t = platform::tls();
    t.cpu.set(cpu);
    t.leased.set(leased);
}

#[test]
fn attach_scan_skips_reserved_slots() {
    let mut slots = [0, 0, 2, 2];
    let next = bpftime_rs_handler_table_next_live;
    unsafe {
        let p = slots.as_mut_ptr();
        let ticket = bpftime_rs_handler_table_prepare(p, 4, 1, false);
        assert!(bpftime_rs_handler_table_finish(p, 4, 1, ticket, true));
        assert!(bpftime_rs_handler_table_installed(p, 4, 1));
        assert_eq!(next(core::ptr::null(), 4, 0), -1);
        assert_eq!(next(p, 4, -1), -1);
        assert_eq!(next(p, 4, 0), 2);
        assert_eq!(next(p, 4, 3), 3);
        assert_eq!(next(p, 4, 4), -1);
        assert!(bpftime_rs_handler_table_publish(p, 4, 1, ticket));
        assert_eq!(next(p, 4, 0), 1);
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod synthetic_tests {
    use super::*;
    use algorithms::{FSBASE, TLS_SET};
    use sys::task::{SIZE, STACK, TASK};

    #[test]
    fn task_helpers_share_only_the_calling_threads_storage() {
        extern crate std;
        unsafe {
            bpftime_rs_init_tasks();
            sys::task::prepare();
            let mut stack = -1;
            kernel_layout(&mut stack, &mut -1, &mut -1, &mut -1);
            let stack = usize::try_from(stack).unwrap_or(4096);
            let check = || {
                assert_eq!(current_task_addr(0, 0, 0, 0, 0), TASK as u64);
                let base = bpftime_get_current_task(0, 0, 0, 0, 0) as usize;
                assert_ne!(base, 0);
                let mut word = 0usize;
                let dst = &raw mut word as usize;
                for (pos, value) in [
                    (sys::task::tp_offset() as usize, sys::task::tp() as usize),
                    (stack, STACK),
                ] {
                    assert_eq!(bpftime_probe_read(dst, 8, TASK + pos, 0, 0), 0);
                    assert_eq!(word, value);
                    assert_eq!(((base + pos) as *const usize).read_unaligned(), value);
                }
                base
            };
            let base = check();
            std::thread::scope(|s| {
                s.spawn(|| {
                    let mut byte = 0u8;
                    assert_eq!(
                        bpftime_probe_read(&raw mut byte as usize, 1, TASK, 0, 0),
                        -EFAULT
                    );
                    assert_ne!(base, check());
                });
            });
            assert_eq!(bpftime_get_current_task(0, 0, 0, 0, 0) as usize, base);
            let mut buf = [0xab_u8; 8];
            let dst = buf.as_mut_ptr() as usize;
            for end in [STACK, STACK + SIZE] {
                assert_eq!(bpftime_probe_read(dst, 8, end - 7, 0, 0), -EFAULT);
                assert_eq!(bpftime_probe_read(dst, 8, end - 8, 0, 0), 0);
                assert_eq!(buf, [0; 8]);
            }
            ((base + SIZE - 3) as *mut u8).copy_from_nonoverlapping(b"abc".as_ptr(), 3);
            let read = |n| bpf_probe_read_str(dst, n, (STACK - 3) as u64, 0, 0);
            assert_eq!(read(3), 3);
            assert_eq!(&buf[..3], b"ab\0");
            assert_eq!(read(8), -EFAULT);
            assert_eq!(buf, [0; 8]);
            assert_eq!(bpf_probe_read_str(dst, 8, STACK as u64, 0, 0), 1);
        }
    }

    #[test]
    fn stub_reads_are_bounded_and_leave_errno_unchanged() {
        unsafe {
            let off = sys::task::tp_offset() as u32;
            let err = procfs::__errno_location();
            let before = err.read();
            let mut buf = [0xab_u8; 129];
            let dst = buf.as_mut_ptr() as usize;
            let read = |n, addr| bpftime_probe_read(dst, n, addr, 0, 0);
            assert_eq!(read(0, FSBASE), 0);
            assert_eq!(read(1, FSBASE), 0);
            assert_eq!(&buf[..2], &[0x48, 0xab]);
            assert_eq!(read(128, FSBASE), 0);
            assert_eq!(&buf[..3], &[0x48, 0x89, 0xb7]);
            assert_eq!(&buf[3..7], &off.to_le_bytes());
            assert_eq!(&buf[7..128], &[0; 121]);
            assert_eq!(buf[128], 0xab);
            assert_eq!(read(4, FSBASE + 3), 0);
            assert_eq!(&buf[..4], &off.to_le_bytes());
            assert_eq!(read(4, TLS_SET), 0);
            assert_eq!(
                &buf[..4],
                &(0xf9400000u32 | ((off / 8) << 10)).to_le_bytes()
            );
            for addr in [FSBASE, TLS_SET] {
                assert_eq!(read(1, addr + 127), 0);
                assert_eq!(buf[0], 0);
                assert_eq!(read(2, addr + 127), -EFAULT);
                assert_eq!(read(129, addr), -EFAULT);
                assert_eq!(read(1, addr + 128), -EFAULT);
            }
            assert_eq!(bpf_probe_read_str(dst, 128, (FSBASE + 127) as u64, 0, 0), 1);
            assert_eq!(bpftime_probe_write_user(FSBASE, dst, 1, 0, 0), -EFAULT);
            assert_eq!(read(-1, FSBASE), -EFAULT);
            assert_eq!(read(8, usize::MAX - 2), -EFAULT);
            assert_eq!(bpftime_probe_read(0, 1, TASK, 0, 0), -EFAULT);
            if checked_read() {
                assert_eq!(bpftime_probe_read(0x10000, 1, FSBASE, 0, 0), -EFAULT);
                assert_eq!(bpf_probe_read_str(0x10000, 1, STACK as u64, 0, 0), -EFAULT);
                assert_eq!(read(1, 1), -EFAULT);
            }
            assert_eq!(err.read(), before);
        }
    }
}

#[test]
fn missing_storage_fails_before_access() {
    use core::ptr::{null, null_mut};
    unsafe {
        assert!(!bpftime_rs_pid_update(null(), 1, 1, true));
        assert_eq!(bpftime_rs_handler_table_find_free(null(), 1), -1);
        assert!(bpftime_rs_hash_lookup_ptr(null_mut(), &1, null_mut(), 0).is_null());
        assert_eq!(queue::push(null_mut(), &1, 0), -sys::EINVAL);
        assert!(stack_trace::valid(None).is_none());
        assert_eq!(probe_read_str(null_mut(), 1, &0), -sys::EINVAL);
    }
}

// By-value ebpf_ufunc_func_info with integer type tags.
#[repr(C)]
pub(crate) struct Ufunc {
    pub name: [u8; 64],
    pub func: Ptr,
    pub ret: u32,
    pub args: [u32; 6],
    pub count: i32,
    pub id: i32,
    pub attached: bool,
}
type Resolver = Option<unsafe extern "C" fn(*const c_char) -> Ptr>;
pub(crate) type Ptr = *mut c_void;
type Callback = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;

#[no_mangle]
pub extern "C" fn bpftime_ufunc_value(tag: u32, bits: u64) -> u64 {
    ufunc::value(tag, bits)
}
#[no_mangle]
pub extern "C" fn bpftime_ufunc_register_ufunc(id: u64, info: Ufunc) {
    ufunc::register(id, info)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ufunc_resolve_from_info(f: Ufunc, resolve: Resolver) -> i32 {
    let Some(resolve) = resolve else { return -1 };
    ufunc::resolve(f, |name| resolve(name.as_ptr()))
}
#[no_mangle]
pub unsafe extern "C" fn __ebpf_call_find_ufunc_id(name: *const c_char) -> i64 {
    if name.is_null() {
        return -1;
    }
    ufunc::find(|i| *name.add(i) as u8)
}
#[no_mangle]
pub unsafe extern "C" fn __ebpf_call_ufunc_dispatcher(id: u64, args: u64) -> u64 {
    // Trusted BPF argument words and the registered five-register C ABI.
    ufunc::dispatch(
        id,
        args != 0,
        |i| (args as *const u64).add(i).read_unaligned(),
        |p, [a, b, c, d, e]| core::mem::transmute::<Ptr, Callback>(p)(a, b, c, d, e) as u64,
    )
}

#[repr(C)]
pub struct LogRing {
    pub(crate) head: AtomicU64,
    pub(crate) tail: AtomicU64,
    pub(crate) data: [AtomicU64; 8192],
}

// Caller-owned copy. Negative levels denote raw trace text.
#[repr(C)]
pub struct LogRecord {
    pub(crate) level: i32,
    pub(crate) len: u32,
    pub(crate) data: [u8; 1008],
}

static LOG_RING: AtomicPtr<LogRing> = AtomicPtr::new(null_mut());
// Pair unbind and the reader check with drain entry in a single total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub unsafe extern "C" fn bpftime_bind_log_ring(ring: *mut LogRing) -> bool {
    LOG_RING.store(ring, Ordering::SeqCst);
    DRAINS.load(Ordering::SeqCst) == 0
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_log_emit(level: i32, data: *const u8, len: usize) {
    if data.is_null() {
        return;
    }
    if let Some(ring) = LOG_RING.load(Ordering::Acquire).as_ref() {
        ring.push(
            level,
            core::slice::from_raw_parts(data, len.min(logger::MAX)),
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_log_ring_drain(out: *mut LogRecord, capacity: usize) -> usize {
    if out.is_null() || capacity == 0 {
        return 0;
    }
    DRAINS.fetch_add(1, Ordering::SeqCst);
    let n = LOG_RING.load(Ordering::SeqCst).as_ref().map_or(0, |ring| {
        let records = core::slice::from_raw_parts_mut(out.cast(), capacity.min(ring.slots()));
        ring.drain(records)
    });
    DRAINS.fetch_sub(1, Ordering::SeqCst);
    n
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_shm_remove(name: *const c_char) -> bool {
    session::file(name_bytes(name), sys::shm::unlink) == 0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_shm_status(name: *const c_char) -> i32 {
    let (fd, _) = session::acquire(name_bytes(name), 3);
    if fd < 0 {
        fd
    } else {
        sys::shm::close(fd)
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_shm_exists(name: *const c_char) -> bool {
    bpftime_rs_shm_status(name) == 0
}

#[no_mangle]
pub extern "C" fn bpftime_global_shm_is_initialized() -> bool {
    session::INITIALIZED.load(Acquire)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_initialize_global_shm(mode: i32) {
    let _ = initialize_global_shm(mode);
}

unsafe fn initialize_global_shm(mode: i32) -> Result<(), i32> {
    if !detach_global_shm() {
        return Err(-sys::EBUSY as i32);
    }
    let result = init(mode);
    if result.is_ok() {
        session::INITIALIZED.store(true, Release);
    } else {
        segment::close_session();
    }
    result
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_destroy_global_shm() {
    detach_global_shm();
}

unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    if !bpftime_bind_log_ring(null_mut()) {
        return false;
    }
    if session::INITIALIZED.swap(false, AcqRel) {
        storage::gpu_before_unmap();
        segment::close_session();
    }
    true
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_remove_global_shm() {
    bpftime_rs_shm_remove(shm_name());
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_epoch(p: *const u64, advance: bool) -> u64 {
    session::epoch(p.cast::<core::sync::atomic::AtomicU64>().as_ref(), advance)
}
#[no_mangle]
pub extern "C" fn bpftime_rs_generation() -> u64 {
    session::generation()
}

pub(crate) unsafe fn name_bytes<'a>(p: *const c_char) -> &'a [u8] {
    if p.is_null() {
        &[]
    } else {
        CStr::from_ptr(p).to_bytes()
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_lifecycle_lock(name: *const c_char, reader: bool) -> i32 {
    #[cfg(target_os = "linux")]
    return sys::shm::lock(&session::lock_path(name_bytes(name)), reader);
    #[cfg(target_os = "macos")]
    {
        let _ = (name, reader);
        0
    }
}
#[no_mangle]
pub extern "C" fn bpftime_rs_lifecycle_unlock(fd: i32) {
    #[cfg(target_os = "linux")]
    sys::shm::unlock(fd);
    #[cfg(target_os = "macos")]
    let _ = fd;
}

type Reserve = extern "C" fn(i32) -> i32;
type ReleaseFd = extern "C" fn(i32);
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_allocate(
    table: *const u32,
    n: u32,
    reserve: Option<Reserve>,
    release: Option<ReleaseFd>,
    epoll: Option<Reserve>,
) -> i32 {
    handler_manager::allocate(
        sys::slots(table, n),
        reserve.map(|f| move |fd| f(fd)),
        |fd| {
            if let Some(f) = release {
                f(fd)
            }
        },
        |fd| epoll.is_some_and(|f| f(fd) != 0),
    )
}

// The native variant is constructed once, after validation and fd reservation.
#[repr(C)]
pub struct HandlerInit {
    kind: i32,
    ty: i32,
    id: i32,
    slot: i32,
    name: Name,
    payload: *const u8,
    value: u64,
    aux: usize,
}
impl HandlerInit {
    fn new(kind: i32) -> Self {
        Self {
            kind,
            ty: 0,
            id: 0,
            slot: -1,
            name: core::ptr::null(),
            payload: core::ptr::null(),
            value: 0,
            aux: 0,
        }
    }
    unsafe fn install(self, _p: Ptr, fd: i32) -> i32 {
        handler_manager::install(
            fd,
            if segment::header().is_none() {
                -sys::ENOENT as i32
            } else if fd < 0 {
                bpftime_reserve_fd()
            } else {
                fd
            },
            |slot| install(slot, &self),
            |slot| release(slot),
        )
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_add_prog(
    p: *mut u8,
    fd: i32,
    code: *const u8,
    n: usize,
    name: *const c_char,
    ty: i32,
) -> i32 {
    if n == 0 || crate::prog::instruction_bytes(code, n).is_none() {
        return -EINVAL as i32;
    }
    if name_bytes(name).len() >= 40 {
        return -sys::ENAMETOOLONG;
    }
    HandlerInit {
        ty,
        payload: code,
        aux: n,
        name,
        ..HandlerInit::new(3)
    }
    .install(p.cast(), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_progs_create(
    fd: i32,
    code: *const u8,
    n: usize,
    name: *const c_char,
    ty: i32,
) -> i32 {
    bpftime_rs_add_prog(null_mut(), fd, code, n, name, ty)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_add_map(
    p: *mut u8,
    fd: i32,
    name: *const c_char,
    attr: *const u8,
) -> i32 {
    if attr.is_null() {
        return -EINVAL as i32;
    }
    if name_bytes(name).len() >= 40 {
        return -sys::ENAMETOOLONG;
    }
    HandlerInit {
        name,
        payload: attr,
        slot: fd,
        ..HandlerInit::new(1)
    }
    .install(p.cast(), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_maps_dup(old: i32, new: i32) -> i32 {
    if old == new && new >= 0 {
        return -EINVAL as i32;
    }
    if bpftime_is_map_fd(old) == 0 {
        return -sys::EBADF;
    }
    HandlerInit {
        id: old,
        slot: new,
        ..HandlerInit::new(1)
    }
    .install(null_mut(), new)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 {
    let args = args.cast::<u32>();
    if args.is_null() {
        return -EINVAL as i32;
    }
    let prog = args.read_unaligned();
    let target = args.add(1).read_unaligned();
    let perf = (args.add(2).read_unaligned() == 41).then_some(target);
    if !handler_manager::link_valid(
        prog,
        perf,
        |f| bpftime_is_prog_fd(f) != 0,
        |f| bpftime_is_perf_event_fd(f) != 0,
    ) {
        return -sys::EBADF;
    }
    HandlerInit {
        ty: prog as i32,
        id: target as i32,
        slot: 0,
        // Only BPF_PERF_EVENT initializes the cookie member of the union.
        payload: perf.map_or(core::ptr::null(), |_| args.add(4).cast()),
        ..HandlerInit::new(2)
    }
    .install(null_mut(), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_attach_link(
    fd: i32,
    perf: i32,
    prog: i32,
    cookie: *const u64,
    owner: i32,
) -> i32 {
    if bpftime_is_prog_fd(prog) == 0 || bpftime_is_perf_event_fd(perf) == 0 {
        return -sys::ENOENT as i32;
    }
    HandlerInit {
        ty: prog,
        id: perf,
        slot: owner,
        payload: cookie.cast(),
        ..HandlerInit::new(2)
    }
    .install(null_mut(), fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 {
    bpftime_rs_attach_link(-1, perf, prog, null_mut(), 0)
}

unsafe fn event(
    p: *mut u8,
    fd: i32,
    (ty, id): (i32, i32),
    name: *const c_char,
    value: u64,
    aux: usize,
    custom: bool,
) -> i32 {
    shm::perf::create(
        ty,
        custom,
        name_bytes(name).len(),
        value,
        || spill(name, -1),
        |slot| {
            HandlerInit {
                ty,
                id,
                name,
                slot,
                value,
                aux,
                ..HandlerInit::new(if custom { 5 } else { 4 })
            }
            .install(p.cast(), fd)
        },
        |idx| {
            spill(null_mut(), idx);
        },
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_probe(
    p: *mut u8,
    fd: i32,
    pid: i32,
    name: *const c_char,
    value: u64,
    ty: i32,
    aux: usize,
) -> i32 {
    let rc = event(p, fd, (ty, pid), name, value, aux, false);
    if rc >= 0 && matches!(ty, 6 | 7) {
        if let Some(ring) = LOG_RING.load(Acquire).as_ref() {
            log_named(
                ring,
                2,
                c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx",
                name,
                value,
            );
        }
    }
    rc
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_create(
    fd: i32,
    pid: i32,
    name: *const c_char,
    value: u64,
    ret: bool,
    aux: usize,
) -> i32 {
    bpftime_rs_probe(null_mut(), fd, pid, name, value, 6 + ret as i32, aux)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_kprobe_create(
    fd: i32,
    name: *const c_char,
    value: u64,
    ret: bool,
    aux: usize,
) -> i32 {
    bpftime_rs_probe(null_mut(), fd, 0, name, value, 8 + ret as i32, aux)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_add_ureplace_or_override(
    fd: i32,
    pid: i32,
    name: *const c_char,
    offset: u64,
    replace: bool,
) -> i32 {
    bpftime_rs_probe(null_mut(), fd, pid, name, offset, 1008 + replace as i32, 0)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_add_custom_perf_event(ty: i32, name: *const c_char) -> i32 {
    event(null_mut(), -1, (ty, 0), name, 0, 0, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rocm_attach_create(
    fd: i32,
    name: *const c_char,
    ret: bool,
) -> i32 {
    let mut buf = [0u8; 2048];
    let prefix: &[u8] = if ret { b"rocm:exit:" } else { b"rocm:entry:" };
    let name = name_bytes(name);
    if name.len() >= buf.len() - prefix.len() {
        return -sys::ENAMETOOLONG;
    }
    for (out, &b) in buf.iter_mut().zip(prefix.iter().chain(name)) {
        *out = b;
    }
    event(null_mut(), fd, (1018, 0), buf.as_ptr().cast(), 0, 0, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_tracepoint_create(fd: i32, pid: i32, id: i32) -> i32 {
    event(null_mut(), fd, (2, pid), null_mut(), id as u64, 0, false)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_add_software_perf_event_at(
    fd: i32,
    cpu: i32,
    sample: i32,
    config: i64,
) -> i32 {
    event(
        null_mut(),
        fd,
        (1, cpu),
        null_mut(),
        config as u64,
        sample as usize,
        false,
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_add_software_perf_event(
    cpu: i32,
    sample: i32,
    config: i64,
) -> i32 {
    bpftime_add_software_perf_event_at(-1, cpu, sample, config)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_is_map_fd(fd: i32) -> i32 {
    get(fd, 1).is_some() as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_prog_fd(fd: i32) -> i32 {
    get(fd, 3).is_some() as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_perf_event_fd(fd: i32) -> i32 {
    get(fd, 4).is_some() as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_ringbuf_map(fd: i32) -> i32 {
    (get(fd, 1).map_or(-1, |h| h.ty) == 27) as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_array_map(fd: i32) -> i32 {
    (get(fd, 1).map_or(-1, |h| h.ty) == 2) as i32
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_prog_array(fd: i32) -> i32 {
    (get(fd, 1).map_or(-1, |h| h.ty) == 3) as i32
}
#[no_mangle]
pub extern "C" fn bpftime_translate_shared_map_type_to_kernel_map_type(ty: i32) -> i32 {
    if ty == 1504 {
        2
    } else {
        ty
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_lookup_elem(fd: i32, k: *const u8) -> *const u8 {
    bpftime_map_lookup_elem_with_origin(fd, k, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_update_elem(
    fd: i32,
    k: *const u8,
    v: *const u8,
    flags: u64,
) -> i64 {
    bpftime_map_update_elem_with_origin(fd, k, v, flags, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_map_delete_elem(fd: i32, k: *const u8) -> i64 {
    bpftime_map_delete_elem_with_origin(fd, k, true)
}
#[no_mangle]
pub unsafe extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    if bpftime_is_map_fd(fd as i32) != 0 {
        fd as u64
    } else {
        u64::MAX
    }
}
#[no_mangle]
pub unsafe extern "C" fn map_val(map: u64) -> u64 {
    // Keep the large relocation scratch off the common stack frame.
    #[inline(never)]
    unsafe fn first<const N: usize>(fd: i32) -> u64 {
        let mut key = [0u64; N];
        let p = key.as_mut_ptr().cast();
        if bpftime_map_get_next_key(fd, core::ptr::null(), p) < 0 {
            return 0;
        }
        bpftime_map_lookup_elem_with_origin(fd, p, false) as u64
    }
    match get(map as i32, 1).map_or(0, |h| h.attr.key_size) {
        0..=512 => first::<64>(map as i32),
        513..=4096 => first::<512>(map as i32),
        _ => 0,
    }
}

#[repr(C)]
pub struct RingView {
    data: *mut u8,
    tail: *mut u64,
    head: *mut u64,
    cap: u32,
    lock: *const ShmLock,
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ringbuf_reserve(fd: i32, size: u64) -> *mut u8 {
    bpftime_ring_reserve(fd, size, null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ring_reserve(fd: i32, size: u64, err: *mut i32) -> *mut u8 {
    let r = ring_view(fd);
    let Some(lock) = r.lock.as_ref() else {
        return null_mut();
    };
    let _guard = match lock.acquire(false) {
        Ok(guard) => guard,
        Err(rc) if err.is_aligned() => return fail(err, rc.into()),
        Err(_) => return null_mut(),
    };
    bpftime_rs_ringbuf_reserve(r.data, r.tail, r.head, r.cap, size as usize, fd, err)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ringbuf_submit(fd: i32, data: *mut u8, discard: i32) {
    let r = ring_view(fd);
    bpftime_rs_ringbuf_submit(r.data, r.cap, data, (discard != 0) as u8);
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_ringbuf_consumer_page(fd: i32) -> *mut u8 {
    ring_view(fd).tail.cast()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_ringbuf_producer_page(fd: i32) -> *mut u8 {
    ring_view(fd).head.cast()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_poll_from_ringbuf(
    fd: i32,
    ctx: *mut c_void,
    cb: Option<RingbufFetchCb>,
) -> i32 {
    let r = ring_view(fd);
    bpftime_rs_ringbuf_fetch(r.data, r.head, r.tail, r.cap, cb, ctx)
}
unsafe fn set_enabled(fd: i32, value: bool) -> i32 {
    let enabled = get(fd, 4).map_or(null_mut(), |h| (&raw const h.enabled).cast_mut());
    if enabled.is_null() {
        return -sys::ENOENT as i32;
    }
    bpftime_rs_perf_set_enabled(enabled, value)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_perf_event_enable(fd: i32) -> i32 {
    set_enabled(fd, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_perf_event_disable(fd: i32) -> i32 {
    set_enabled(fd, false)
}
unsafe fn program(
    fd: i32,
    idx: i32,
) -> Option<(impl ExactSizeIterator<Item = Insn> + Clone, i32, bool)> {
    let h = get(fd, 3)?;
    Some((
        instructions(h.data(), h.aux),
        h.ty,
        idx >= 0 && matching_rules(h.name.as_ptr(), idx).next().is_some(),
    ))
}
unsafe fn chain_flags(p: &ProgState) -> u8 {
    handler_manager::async_flags(
        p.fd,
        p.async_bits,
        matching_rules(p.name, -1).next().is_some(),
        |f, i| program(f, i),
        |f| {
            let h = get(f, 1).filter(|h| h.ty == 3)?;
            let p = bpftime_map_storage(f).cast::<u32>();
            Some((0..h.attr.max_ents as usize).map(move |i| load32(p.add(i)) as i32))
        },
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    if bpftime_is_map_fd(fd) == 0 {
        return 0;
    }
    let mut i = bpftime_next_live(0);
    while i >= 0 {
        if program(i, -1)
            .is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
        {
            return 1;
        }
        i = bpftime_next_live(i + 1);
    }
    0
}

fn handoff(guard: Option<ShmLockGuard<'_>>) -> bool {
    guard.map(core::mem::forget).is_some()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_init(m: *const ShmLock) -> bool {
    (*m).init()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_destroy(m: *const ShmLock) {
    (*m).destroy()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_is_ready(m: *const ShmLock) -> bool {
    (*m).ready()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_acquire(m: *const ShmLock, blocking: bool) -> i32 {
    (*m).acquire(blocking)
        .map(core::mem::forget)
        .err()
        .unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_try_acquire(m: *const ShmLock) -> bool {
    handoff((*m).take(false))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_try_acquire_bounded(m: *const ShmLock, n: u32) -> bool {
    handoff((*m).try_lock_bounded(n))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_release(m: *const ShmLock) {
    (*m).release()
}
unsafe fn locks<'a>(p: *const ShmLock, n: i32) -> &'a [ShmLock] {
    if p.is_null() || n <= 0 {
        &[]
    } else {
        core::slice::from_raw_parts(p, n as usize)
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_try_lease_slot(
    p: *const ShmLock,
    n: i32,
    cpu: i32,
) -> i32 {
    lock::try_lease_slot(locks(p, n), cpu)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_lock_release_slot(p: *const ShmLock, n: i32, slot: i32) {
    lock::release_slot(locks(p, n), slot, |m| m.release())
}
#[no_mangle]
pub extern "C" fn bpftime_shm_lock_trylock_skips() -> u64 {
    lock::SHM_TRYLOCK_SKIPS.load(core::sync::atomic::Ordering::Relaxed)
}

#[repr(C)]
pub struct AsyncRule {
    pub(crate) is_index: bool,
    pub(crate) prog_index: i32,
    pub(crate) nth: u8,
    pub(crate) pattern: [c_char; 32],
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_rules(spec: Name, out: *mut AsyncRule, n: u32) -> u32 {
    session::rules(name_bytes(spec))
        .take(n as usize)
        .enumerate()
        .map(|(i, r)| out.add(i).write(r))
        .count() as u32
}

#[repr(C)]
pub struct AsyncSlots {
    pub(crate) lock: Ptr,
    pub(crate) ready: Ptr,
    pub(crate) executing: Ptr,
    pub(crate) seed: Ptr,
    pub(crate) dead: Ptr,
    pub(crate) stride: usize,
    pub(crate) capacity: u32,
    pub(crate) base: i32,
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_drop_targets(head: *const u8) {
    sys::tail::drop_targets(head.cast())
}

#[repr(C)]
pub struct AsyncFrame {
    pub(crate) ready: core::sync::atomic::AtomicU8,
    pub(crate) executing: core::sync::atomic::AtomicU8,
    pub(crate) tail_call_depth: u8,
    pub(crate) has_cookie: u8,
    pub(crate) target_prog_fd: i32,
    pub(crate) pid: i32,
    pub(crate) tid: i32,
    pub(crate) ctx_len: u32,
    pub(crate) stack_len: u32,
    pub(crate) comm: [c_char; 16],
    pub(crate) fsbase: u64,
    pub(crate) stack_rsp: usize,
    pub(crate) ktime_ns: u64,
    pub(crate) attach_cookie: u64,
    pub(crate) func_ip: u64,
    pub(crate) ctx_buf: [u8; 320],
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_init_tasks() {
    sys::task::init()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_reset_identity() {
    CACHED_PID = getpid();
    sys::task::after_fork();
    tls().write_bytes(0, 1);
    COMM.store(null_mut(), Release);
    #[cfg(target_os = "linux")]
    helpers::identity::reset()
}

static KERNEL: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static ATTACH: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[no_mangle]
pub extern "C" fn bpftime_set_hooks(kind: i32, hooks: Ptr) {
    match kind {
        1 => &KERNEL,
        3 => &ATTACH,
        _ => return,
    }
    .store(hooks, Release)
}
#[repr(C)]
struct KernelHooks {
    size: unsafe extern "C" fn(MapAttr) -> usize,
    init: unsafe extern "C" fn(i32, MapAttr, Ptr),
    drop: unsafe extern "C" fn(i32, Ptr),
    lookup: unsafe extern "C" fn(i32, Ptr, *const u8) -> *mut u8,
    update: unsafe extern "C" fn(i32, Ptr, *const u8, *const u8, u64) -> i64,
    delete: unsafe extern "C" fn(i32, Ptr, *const u8) -> i64,
    next: unsafe extern "C" fn(i32, Ptr, *const u8, *mut u8) -> i32,
    output: unsafe extern "C" fn(Ptr, *const u8, usize) -> i64,
    run: unsafe extern "C" fn(i32, Ptr, usize, *mut u64) -> i64,
    layout: unsafe extern "C" fn(*mut i64, *mut i64, *mut i64, *mut i64) -> bool,
}
unsafe fn kernel() -> Option<&'static KernelHooks> {
    KERNEL.load(Acquire).cast::<KernelHooks>().as_ref()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shared_perf_event_output(
    fd: i32,
    data: *const u8,
    len: usize,
) -> i32 {
    if !get(fd, 1).is_some_and(|h| h.ty == 1004) {
        return -EINVAL as i32;
    }
    kernel().map_or(-sys::ENOTSUP as i32, |k| {
        (k.output)(bpftime_map_storage(fd).cast(), data, len) as i32
    })
}
pub(crate) unsafe fn kernel_run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    kernel().map_or(-sys::ENOTSUP, |k| (k.run)(fd, ctx, len, out))
}
pub(crate) unsafe fn kernel_layout(
    stack: *mut i64,
    tp: *mut i64,
    pid: *mut i64,
    tgid: *mut i64,
) -> bool {
    kernel().is_some_and(|k| (k.layout)(stack, tp, pid, tgid))
}
unsafe extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    segment::bounds(addr, n)
}
unsafe fn audit_message(name: Name, _pc: i64, _imm: i32, rejected: bool) {
    if rejected {
        let s = name_bytes(name);
        bpftime_log_emit(4, s.as_ptr(), s.len())
    }
}
pub(crate) static mut FORK_STATUS: i32 = -1;
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00101")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static START: unsafe extern "C" fn() = startup;
unsafe extern "C" fn startup() {
    extern "C" {
        fn pthread_atfork(a: usize, b: usize, c: unsafe extern "C" fn()) -> i32;
    }
    CACHED_PID = getpid();
    defaults();
    sys::task::init();
    FORK_STATUS = pthread_atfork(0, 0, bpftime_rs_reset_identity);
}

static mut CACHED_PID: i32 = 0;
#[no_mangle]
pub unsafe extern "C" fn bpftime_tls_state() -> *mut HelperTls {
    tls()
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_capacity() -> usize {
    segment::table().len()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_state_mapping(size: *mut usize) -> Ptr {
    let (Some(h), Some(size)) = (segment::header(), size.as_mut()) else {
        return null_mut();
    };
    *size = h.size;
    segment::base().cast()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_in_shm(p: Ptr) -> bool {
    p.cast() != segment::base() && segment::bounds(p as u64, 1)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ready(fd: i32) -> bool {
    if let Some(sw) = bpftime_perf_data(fd).as_ref() {
        if !sys::atom8((&raw const sw.ready).cast_mut().cast())
            .load(Acquire)
            .eq(&0)
        {
            let b = segment::base().wrapping_add(sw.mapping.offset);
            return bpftime_rs_perf_ring_has_data(b.add(1024), b.add(1032));
        }
        return false;
    }
    let r = ring_view(fd);
    !r.data.is_null() && bpftime_rs_ringbuf_has_data(r.data, r.tail, r.head, r.cap) != 0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_release_fd(fd: i32) {
    release(fd)
}

#[no_mangle]
pub extern "C" fn bpftime_created() -> bool {
    segment::created()
}
