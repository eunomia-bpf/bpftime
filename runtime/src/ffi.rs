// SPDX-License-Identifier: MIT
//! C ABI boundary for the runtime.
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
pub(crate) struct AttachRegistry {
    pub len: AtomicU32,
    pub types: [AtomicU32; 64],
    pub backends: [AtomicU32; 64],
}
#[path = "attach/owner.rs"]
mod owner;
pub(crate) use owner::*;
record!(BootstrapConfig {
    global_shm_name: [c_char; 256],
    allow_process: [c_char; 1024],
    deny_process: [c_char; 1024],
    log_output: [c_char; 1024],
    host_procfs: [c_char; 1024],
    system_analysis_tpbase_offset: u64,
    has_system_analysis_tpbase_offset: bool,
    has_log_output: bool,
    enable_agent_ipc: bool,
    go_seccomp: bool,
    invalid_process_filter: bool,
});
record!(RuntimeConfig {
    probe_read_window_bytes: u32,
    probe_read_lookbehind_bytes: u32,
    debug: bool,
    jit_enabled: bool,
    enable_kernel_helper_group: bool,
    enable_ufunc_helper_group: bool,
    enable_shm_maps_helper_group: bool,
    verifier_mode: u32,
    allow_non_buildin_map_types: bool,
    enable_frida_fuzzy_backtracer: bool,
    shm_memory_size: i32,
    max_fd_count: usize,
    logger_output_path: [c_char; 1024],
    vm_name: [c_char; 128],
    enable_gpu_gdrcopy: bool,
    gpu_gdrcopy_max_per_key_bytes: u64,
    map_gpu_thread_count: u64,
    has_map_gpu_thread_count: bool,
    async_tail_call_rules: [c_char; 256],
    async_tail_call_queue_size: u32,
    async_tail_call_stack_size: u32,
});

// Consume each value before the next getenv. As in C, callers must keep
// the environment stable during startup/reload.
pub(crate) fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    extern "C" {
        fn getenv(name: Name) -> Name;
    }
    let p = unsafe { getenv(key.as_ptr()) };
    read((!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() }))
}
export!(unsafe fn bpftime_rs_bootstrap_config(config: *mut BootstrapConfig) =>
    config.as_mut().into_iter().for_each(crate::config::bootstrap));
export!(unsafe fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig =>
    crate::config::defaults(name_bytes(vm), name_bytes(log)));
export!(unsafe fn bpftime_rs_config_from_env(config: *mut RuntimeConfig) =>
    config.as_mut().into_iter().for_each(crate::config::apply));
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
export!(fn bpftime_rs_map_is_gpu(t: i32) -> bool => dispatch::is_gpu(t));
export!(unsafe fn bpftime_register_map_ops(ty: i32, ops: *const u8) -> i32 => storage::register(ty, ops));
export!(fn bpftime_rs_trace_plan(key: u32, size: u32, n: u32) -> StackTraceMap => stack_trace::trace_plan(key, size, n));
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
unsafe fn map_init_data(p: &MapPlan, data: *mut u8) {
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
#[cfg(hosted)]
pub use storage::{
    bpftime_map_get_next_key, bpftime_map_value_size_from_syscall, bpftime_maps_create,
};
pub(crate) use table::*;
#[cfg(hosted)]
pub use table::{
    bpftime_close, bpftime_get_software_perf_event_raw_buffer, bpftime_next_live, MapAttr,
};

#[cfg(hosted)]
impl MapAttr {
    pub fn new(ty: i32, key_size: u32, value_size: u32, max_ents: u32, flags: u64) -> Self {
        Self {
            ty,
            key_size,
            value_size,
            max_ents,
            flags,
            ..unsafe { core::mem::zeroed() }
        }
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
export!(unsafe fn bpftime_rs_bloom_push(h: *mut BloomFilter, value: *const u8, flags: u64) -> i64 =>
    bloom_filter::access(h.as_ref(), flags, |m| m.apply(value, true)));
export!(unsafe fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 =>
    bloom_filter::access(h.as_ref(), 0, |m| m.apply(value, false)));
export!(unsafe fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 =>
    stack_trace::hash_frames(count, frames.is_null(), |i| frames.add(i).read_unaligned()));
export!(unsafe fn bpftime_rs_stacktrace_fill(h: *mut StackTraceMap, frames: *const u64,
    count: usize, reuse: u8, fast: u8) -> i64 =>
    stack_trace::valid(h.as_ref()).map_or(-EINVAL, |m| stack_trace::fill(m, frames, count, (reuse, fast))));
export!(unsafe fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 =>
    stack_trace::valid(h.as_ref()).map_or(null_mut(), |m| stack_trace::lookup(m, key)));
export!(unsafe fn bpftime_rs_stacktrace_remove(h: *mut StackTraceMap, key: u32, out: *mut u64) -> i64 =>
    stack_trace::valid(h.as_ref()).map_or(-EINVAL, |m| stack_trace::remove(m, key, out)));
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_lookup(
    base: *mut u8,
    key: *const u8,
    err_out: *mut i32,
) -> *mut u8 {
    let (h, p) = some_or_return!(
        lpm_trie::checked_key(Trie::at(base), sys::read_key(key)),
        fail(err_out, -EINVAL)
    );
    h.lookup(key, p, err_out)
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
export!(unsafe fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 => lpm_trie::entry_count(Trie::at(base.cast_mut())));
export!(unsafe fn bpftime_rs_hash_count(base: *mut u8) -> u64 => hash::count(base.cast::<hash::Map>().as_ref()));
export!(unsafe fn bpftime_rs_hash_lookup_ptr(base: *mut u8, key: *const u8, value_out: *mut u8,
    mark_used: u32) -> *mut u8 =>
    hash::lookup(base.cast::<hash::Map>().as_ref(), |m| m.find(key, value_out, mark_used)));
export!(unsafe fn bpftime_rs_hash_hash(key: *const u8, key_size: usize) -> u64 => hash::hash(key_size, |n| hash::read(key, n)));
fn resolve_cpu(cpu: i32) -> i32 {
    return_if!(cpu == i32::MIN, platform::my_sched_getcpu());
    cpu
}
#[inline(always)]
unsafe fn array_lookup(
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
        let base = bpftime_rs_hash_lookup_ptr(d, k, null_mut(), 1);
        return_if!(base.is_null(), fail(err, -sys::ENOENT));
        // Map creation checked the full slot count and stride product.
        base.wrapping_add(cpu as usize * array::stride(self.size))
    }
}
#[inline(always)]
unsafe fn array_update(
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
export!(fn bpftime_rs_hash_next_prime(n: usize) -> usize => hash::next_prime(n));
export!(fn bpftime_rs_hash_next_pow2(n: usize) -> usize => hash::next_pow2(n));
record!(StackBounds {
    lo: usize,
    hi: usize
});
#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use helpers::identity;
    extern "C" {
        pub(super) fn __errno_location() -> *const i32;
    }
    pub(crate) unsafe fn probe_pid() -> i32 {
        return_if!(FORK_STATUS == 0, CACHED_PID);
        getpid()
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
        return_if!(fd < 0, None);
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
                return_if!(end == 0, None);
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
        return_if!(cfg.is_null(), id);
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
    return_if!(
        dst == 0 || size > isize::MAX as u64 || dst.checked_add(size).is_none(),
        (-sys::EINVAL) as u64
    );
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
// Linux optional clocks have distinct fallbacks. Darwin uses the regular clocks.
fn clock_or(id: i32, fallback: impl FnOnce() -> u64) -> u64 {
    #[cfg(target_os = "linux")]
    return sys::helpers::optional_clock(id).unwrap_or_else(fallback);
    #[cfg(target_os = "macos")]
    {
        let _ = id;
        fallback()
    }
}
fn monotonic() -> u64 {
    bpftime_rs_clock(algorithms::MONOTONIC)
}
#[no_mangle]
pub extern "C" fn bpftime_ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    clock_or(7, monotonic)
}
#[no_mangle]
pub extern "C" fn bpf_get_current_uid_gid(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (u64::from(getgid()) << 32) | u64::from(getuid()) }
}
export!(fn bpftime_get_smp_processor_id() -> u64 => platform::my_sched_getcpu().max(0) as u64);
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
    return_if!((from_size | to_size) & 3 != 0, -sys::EINVAL);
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
    return_if!(a.is_null() || b.is_null(), -sys::EINVAL);
    algorithms::strncmp(size as usize, |i| (*a.add(i), *b.add(i)))
}
record!(ProbeWindow {
    base: usize,
    len: usize,
    generation: u64,
    prev: usize,
    storage: [u8; 512]
});
#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(window: *mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let mut config = 0;
    let generation = event_generation(&mut config);
    let w = &mut *window;
    // The low bits encode window size plus one. Zero selects the defaults.
    return_if!(
        generation == 0 || config == 1,
        probe_copy(0, dst, src, size, false)
    );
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
            return_if!(
                checked,
                probe_copy(0, dst + i, buf.as_ptr() as usize, buf.len(), true) == 0
            );
            // Unchecked builds still read remote samples through the kernel.
            copy_nonoverlapping(buf.as_ptr(), (dst + i) as *mut u8, buf.len());
            true
        },
    )
}
unsafe fn probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    return_if!(dst.is_null() || src.is_null(), -sys::EINVAL);
    algorithms::read_str(size as usize, |i| *src.add(i), |i, b| dst.add(i).write(b))
}
// Only the caller initializing the BSS slot or a private buffer can write here.
#[cfg(target_os = "macos")]
unsafe fn read_comm(_: *mut c_char, _: usize) -> Name {
    extern "C" {
        fn getprogname() -> Name;
    }
    getprogname()
}
#[cfg(target_os = "linux")]
unsafe fn read_comm(path: *mut c_char, size: usize) -> Name {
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
    return_if!(
        !valid_buffer(fmt, limit) || (!trace && !valid_buffer(dst, size)),
        -EINVAL
    );
    return_if!(
        len > 96 || !len.is_multiple_of(8) || !valid_buffer(data, len),
        -sys::EINVAL
    );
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
        let msg = some_or_return!(buf.get(..used), -sys::ENOSPC);
        bpftime_log_emit(-1, msg.as_ptr(), msg.len());
    } else if size != 0 {
        out.add(used.min(cap)).write(0);
    }
    used as i64 + i64::from(!trace)
}
export!(unsafe fn bpftime_trace_printk(fmt: u64, size: u64, a: u64, b: u64, c: u64) -> u64 =>
    format_output(0, size, fmt, [a, b, c].as_ptr() as u64, 24, true).min(0) as u64);
export!(unsafe fn bpftime_trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 =>
    format_output(0, size, fmt, data, len, true) as u64);
export!(unsafe fn bpftime_snprintf(dst: u64, size: u64, fmt: u64, data: u64, len: u64) -> u64 =>
    format_output(dst, size, fmt, data, len, false) as u64);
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
record!(PerfSample {
    pid: i32, tid: i32, fsbase: u64, stack_rsp: usize, stack_data: *const u8, stack_len: usize, comm: Name, ktime_ns: u64,
    has_cookie: bool, attach_cookie: u64, func_ip: u64,
});
record!(HelperTls {
    sample: *const PerfSample, host: u64, local: u64, random: u64, depth: u32, pushing: bool, cache: *mut *const u8,
    window: ProbeWindow, stack: StackBounds, scratch: i32,
});
extern "C" {
    fn getpid() -> i32;
}
export!(fn bpftime_seq_write(_: u64, _: u64, _: u64) -> u64 => -sys::EOPNOTSUPP as u64);
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_prandom_u32() -> u64 {
    let t = tls();
    let state = &raw mut (*t).random;
    let seed = if *state == 0 {
        prng_seed(state)
    } else {
        *state
    };
    let (next, value) = algorithms::prandom(seed);
    *state = next;
    value as u64
}
export!(unsafe fn bpftime_ktime_get_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 =>
    sample_clock(monotonic));
#[no_mangle]
pub unsafe extern "C" fn bpf_ktime_get_coarse_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    sample_clock(|| {
        clock_or(6, || {
            if cfg!(target_os = "linux") {
                0
            } else {
                monotonic()
            }
        })
    })
}
unsafe fn sample() -> Option<&'static PerfSample> {
    (*tls()).sample.as_ref()
}
unsafe fn sample_clock(clock: impl FnOnce() -> u64) -> u64 {
    sample()
        .map(|s| s.ktime_ns)
        .filter(|&ns| ns != 0)
        .unwrap_or_else(clock)
}
#[no_mangle]
pub extern "C" fn bpftime_ktime_get_tai_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    clock_or(11, || {
        if cfg!(target_os = "linux") {
            0
        } else {
            bpftime_rs_clock(0)
        }
    })
}
pub(crate) unsafe fn local_identity() -> u64 {
    let t = tls();
    if (*t).local == 0 {
        let id = ((getpid() as u64) << 32) | sys::helpers::tid() as u64;
        return_if!(FORK_STATUS != 0, id);
        (*t).local = id;
    }
    (*t).local
}
export!(unsafe fn bpftime_get_current_pid_tgid(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => identity());
#[inline(always)]
pub(crate) unsafe fn identity() -> u64 {
    let t = tls();
    if let Some(s) = (*t).sample.as_ref().filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    return_if!((*t).host != 0, (*t).host);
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
export!(unsafe fn bpftime_get_current_task(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => sys::task::current());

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
    let mut name = sample().map_or(null_mut(), |s| s.comm.cast_mut());
    return_if!(
        dst.is_null() || !valid_buffer(dst as u64, size as u64),
        -EFAULT
    );
    return_if!(size == 0, -EINVAL);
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
export!(unsafe fn bpftime_get_current_comm(dst: u64, n: u64, _: u64, _: u64, _: u64) -> u64 =>
    comm(dst as *mut c_char, n as usize) as u64);
unsafe fn write_out<T>(out: *mut T, value: T) {
    if !out.is_null() {
        out.write(value)
    }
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
    let task = (*sys::helpers::local()).task.load(Acquire);
    let data = if helpers::contains(TASK, SIZE, src, n) && !task.is_null() {
        task.add(src - TASK).cast_const()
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
    return_if!(n == 0, 0);
    return_if!(
        !valid_buffer(dst as u64, n as u64) || !valid_buffer(src as u64, n as u64),
        -EFAULT
    );
    if synthetic(src) {
        return synthetic_read(dst, n, src, check_destination());
    }
    #[cfg(target_os = "linux")]
    let (pid, src) = {
        let t = tls();
        match sample() {
            Some(_) if _task && sys::task::contains(src, n) => (0, src),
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
    return_if!(
        checked_read() || pid != 0,
        probe_copy(pid, dst, src, n, false)
    );
    copy(src as *const u8, dst as *mut u8, n);
    0
}
export!(unsafe fn bpftime_probe_read(dst: usize, n: isize, src: usize, _: u64, _: u64) -> i64 => probe(dst, n as usize, src, true));
#[no_mangle]
pub unsafe extern "C" fn bpftime_probe_write_user(
    dst: usize,
    src: usize,
    n: isize,
    _: u64,
    _: u64,
) -> i64 {
    let t = tls();
    return_if!(!(*t).sample.is_null(), -sys::EPERM);
    (*t).window.len = 0;
    (*t).window.generation = 0;
    return_if!(n == 0, 0);
    return_if!(
        n < 0 || dst == 0 || src == 0 || synthetic(dst) || synthetic(src),
        -EFAULT
    );
    if matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0")) {
        copy(src as *const u8, dst as *mut u8, n as usize);
        return 0;
    }
    probe_copy(0, dst, src, n as usize, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    return_if!(n == 0, 0);
    if synthetic(src as usize) {
        return probe_string(dst, n, src as usize, false, check_destination());
    }
    let sample = sample();
    return_if!(
        !checked_read() && sample.is_none_or(|s| s.pid <= 0),
        probe_read_str(dst as *mut u8, n as u64, src as *const u8)
    );
    let exact = sample.is_none() && !sys::helpers::active();
    probe_string(dst, n, src as usize, exact, checked_read())
}
export!(unsafe fn bpftime_tail_call(ctx: u64, array: u64, index: u64) -> i64 =>
    sys::tail::run(ctx, algorithms::map_fd(array), index as i32));
unsafe fn callback(ip: bool) -> u64 {
    let mut signal = false;
    let value = callback_value(ip, &mut signal);
    match sample() {
        Some(s) if !signal && ip && s.func_ip != 0 => s.func_ip,
        Some(s) if !signal && !ip && s.has_cookie => s.attach_cookie,
        _ => value,
    }
}
export!(unsafe fn bpftime_get_func_ip(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => callback(true));
export!(unsafe fn bpftime_get_attach_cookie(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => callback(false));
unsafe extern "C" fn set_retval(v: u64) -> u64 {
    override_value(0, v)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut walk = core::mem::MaybeUninit::uninit();
    let n = walk_stack(walk.as_mut_ptr());
    return_if!(n < 0, n as i64);
    let mut h = core::mem::MaybeUninit::uninit();
    return_if!(!stack_map(algorithms::map_fd(map), h.as_mut_ptr()), -EINVAL);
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
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    if !size.is_multiple_of(8) {
        dst.write_bytes(0, size);
        return -EINVAL;
    }
    let mut walk = core::mem::MaybeUninit::uninit();
    let n = walk_stack(walk.as_mut_ptr());
    return_if!(n < 0, n as i64);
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
    return_if!(n > 0 && skip > n as usize, -EFAULT);
    len as i64
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
#[no_mangle]
pub unsafe extern "C" fn bpftime_xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let start = some_or_return!(helpers::head(data, end, lo, hi, delta), -EINVAL);
    if start < lo {
        copy(data as *const u8, lo as *mut u8, (end - data) as usize);
    }
    p.cast::<u64>().write_unaligned(start.max(lo));
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let next = some_or_return!(helpers::tail(data, end, lo, hi, delta), -EINVAL);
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
record!(HelperEntry {
    id: u32,
    name: Name,
    func: Address
});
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

/// Consumer callback for [`bpftime_poll_from_ringbuf`]; negative stops draining.
type RingbufFetchCb = extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

/// `bpf_ringbuf_query()` lock-free reads; flags: 0 avail, 1 size, 2 consumer,
/// 3 producer, unknown -> 0.
unsafe fn ring_query(fd: i32, flags: u64) -> u64 {
    let r = ring_view(fd);
    return_if!(r.data.is_null(), 0);
    shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags)
}

/// Whether the oldest published record is ready for a consumer.
unsafe fn ringbuf_has_data(fd: i32) -> bool {
    let RingView {
        data,
        tail,
        head,
        cap,
        ..
    } = ring_view(fd);
    let ring = some_or_return!(ringbuf::ring(data, tail, head, cap), false);
    let cons = load64(tail);
    let off = ring.offset(cons);
    cons.is_multiple_of(8) && cons < load64(head) && load32(data.add(off).cast()) & BUSY == 0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ring_reserve(fd: i32, size: u64, err_out: *mut i32) -> *mut u8 {
    let RingView {
        data,
        tail,
        head,
        cap,
        lock,
    } = ring_view(fd);
    let _guard = some_or_return!(
        lock.as_ref().and_then(|m| m.try_lock_bounded(16)),
        null_mut()
    );
    let size = size as usize;
    return_if!(!err_out.is_aligned(), null_mut());
    let ring = some_or_return!(ringbuf::ring(data, tail, head, cap), fail(err_out, -EINVAL));
    let tail = load64(tail);
    let pos = load64(head);
    return_if!(!pos.is_multiple_of(8), fail(err_out, -EINVAL));
    let slot = ringbuf::record_size(size).and_then(|n| ring.reserve(pos, tail, n, Wrap::Pad));
    let slot = match slot {
        Ok(s) => s,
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
#[no_mangle]
pub unsafe extern "C" fn bpftime_ringbuf_submit(fd: i32, sample: *mut u8, discard: i32) {
    let RingView { data, cap, .. } = ring_view(fd);
    let offset = (sample as usize).saturating_sub(data as usize);
    return_if!(
        data.is_null()
            || !(HEADER..=cap as usize).contains(&offset)
            || !sample.cast::<u32>().is_aligned()
    );
    publish_record(data.add(offset - HEADER).cast(), discard);
}
unsafe fn publish_record(header: *mut u32, discard: i32) {
    let len = load32(header) & !BUSY;
    xchg32(header, len | if discard != 0 { DISCARD } else { 0 });
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
#[no_mangle]
pub unsafe extern "C" fn bpftime_poll_from_ringbuf(
    fd: i32,
    ctx: Ptr,
    cb: Option<RingbufFetchCb>,
) -> i32 {
    let RingView {
        data,
        tail,
        head,
        cap,
        ..
    } = ring_view(fd);
    let (ring, callback) =
        some_or_return!(ringbuf::ring(data, tail, head, cap).zip(cb), -EINVAL as i32);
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
            .filter(|&n| n <= cap as usize - off);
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
        return_if!(rc < 0, rc);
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
fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    let rc =
        unsafe { bpftime_map_apply(algorithms::map_fd(map), op, k as _, v as _, flags, false) };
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
export!(fn bpftime_map_update_elem_helper(m: u64, k: u64, v: u64, f: u64, _: u64) -> u64 => map_op(1, m, k, v, f));
export!(fn bpftime_map_delete_elem_helper(m: u64, k: u64, _: u64, _: u64, _: u64) -> u64 => map_op(2, m, k, 0, 0));
export!(fn bpftime_map_push_elem_helper(m: u64, v: u64, f: u64, _: u64, _: u64) -> u64 => map_op(5, m, v, v, f));
export!(fn bpftime_map_pop_elem_helper(m: u64, v: u64, _: u64, _: u64, _: u64) -> u64 => map_op(7, m, v, v, 0));
export!(fn bpftime_map_peek_elem_helper(m: u64, v: u64, _: u64, _: u64, _: u64) -> u64 => map_op(6, m, v, v, 0));

// The BPF helper exposes only success or -1, even for detailed runtime errors.
fn perf_output_result(rc: i32) -> u64 {
    u64::from(rc < 0).wrapping_neg()
}

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
#[no_mangle]
pub unsafe extern "C" fn bpf_perf_event_output(_: u64, m: u64, _: u64, d: u64, sz: u64) -> u64 {
    let fd = algorithms::map_fd(m);
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let ty = get(fd, 1).map_or(-1, |h| h.ty);
    let (data, size) = (d as *const u8, sz as usize);
    #[cfg(target_os = "linux")]
    return_if!(
        ty == 1004,
        perf_output_result(bpftime_shared_perf_event_output(fd, data, size))
    );
    return_if!(ty != 4, u64::MAX);
    let cpu = bpftime_get_perf_output_cpu();
    let slot = bpftime_map_lookup_elem_with_origin(fd, (&cpu as *const i32).cast(), false)
        .cast::<core::sync::atomic::AtomicI32>();
    return_if!(slot.is_null() || !slot.is_aligned(), u64::MAX);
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
    return_if!(
        flags & !3 != 0 || !valid_buffer(data, size),
        -sys::EINVAL as u64
    );
    let buf = bpftime_ringbuf_reserve(algorithms::map_fd(rb), size);
    return_if!(buf.is_null(), u64::MAX);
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
    return_if!(
        data < 8 || !data.is_multiple_of(8) || !in_segment(null_mut(), data - 8, 8),
        -sys::EINVAL as u64
    );
    bpftime_ringbuf_submit(*((data - 4) as *const i32), data as *mut u8, discard);
    0
}
export!(unsafe fn bpf_ringbuf_submit(data: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => commit(data, 0));
export!(unsafe fn bpf_ringbuf_discard(data: u64, _: u64, _: u64, _: u64, _: u64) -> u64 => commit(data, 1));
#[no_mangle]
pub extern "C" fn bpf_ringbuf_query(rb: u64, flags: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { ring_query(algorithms::map_fd(rb), flags) }
}

// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: *const u8, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    let valid = crate::prog::instruction_bytes(p, n).is_some();
    let len = if valid { n } else { 0 };
    (0..len).map(move |i| p.cast::<Insn>().add(i).read_unaligned())
}
export!(unsafe fn bpftime_audit_async_insns(data: *const u8, count: usize) -> u8 =>
    audit::inspect(instructions(data, count), &[], false, false).1);
record!(ProgState {
    owner: *const u8, next: *const u8, name: Name, data: *mut u8, count: usize, vm: *mut c_void, native: Native,
    loaded: bool, signal_ready: bool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, async_cache: AtomicU64, helpers: [u8; 1024],
});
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
        audit::neutralize(code);
    }
    p.vm = ebpf_create(backend);
    ebpf_register_data_bounds_check(p.vm, in_segment, null_mut());
    ebpf_set_lddw_helpers(p.vm, Some(map_ptr_by_fd), None, map_val, None, None);
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_register(p: Program, id: u32, name: Name, func: Ptr) -> i32 {
    let p = &mut *p;
    let slot = some_or_return!(p.helpers.get_mut(id as usize), -EINVAL as i32);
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
    return_if!(once && p.exec_error_logged.swap(1, Ordering::Relaxed) != 0);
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
pub unsafe extern "C" fn bpftime_init_standalone(p: Program) -> Name {
    let vm = (*bpftime_config()).vm_name.as_ptr();
    bpftime_rs_prog_init(p, vm);
    for h in helper_entries(1).iter().chain(helper_entries(2)) {
        bpftime_rs_register(p, h.id, h.name, h.func as Ptr);
    }
    vm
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
    bpftime_init_standalone(&mut p);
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
    if rejected.is_some() {
        let name = name_bytes((*p).name);
        bpftime_log_emit(4, name.as_ptr(), name.len());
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
    }
    0
}
export!(unsafe fn bpftime_rs_async_flags(p: *const ProgState, gen: u64) -> u8 => (*p).flags(gen, || chain_flags(&*p)));
fn current_link() -> *const c_void {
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
    return_if!(out.is_null() || (*p).cuda || (*p).rocm, -EINVAL as i32);
    let flags = match sys::tail::generation() {
        0 => 0,
        g => bpftime_rs_async_flags(p, g),
    };
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { current_link() } else { link };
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
unsafe fn perf_set_enabled(enabled: *mut bool, value: bool) -> i32 {
    let flag = some_or_return!(
        enabled.cast::<core::sync::atomic::AtomicBool>().as_ref(),
        -sys::EINVAL as i32
    );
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
    let ring = some_or_return!(Ring::new(base, tail, head, capacity), -sys::EINVAL as i32);
    return_if!(size > 0 && buf.is_null(), -sys::EINVAL as i32);
    let len = some_or_return!(shm::perf::record_size::<T>(size), -sys::E2BIG as i32);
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
export!(fn bpftime_rs_uprobe_offset_valid(offset: u64) -> bool => shm::perf::uprobe_offset_valid(offset));
record!(PerfMapping {
    offset: usize,
    len: usize
});

// The platform header uses __u64, which need not be the C++ uint64_t typedef.
unsafe fn perf_ring_has_data(head: *const u8, tail: *const u8) -> bool {
    !head.is_null()
        && !tail.is_null()
        && shm::perf::has_data(sys::atom64(head.cast()), sys::atom64(tail.cast()))
}
unsafe fn perf_ring_output(
    (head, tail): (*mut u8, *const u8),
    base: *mut u8,
    capacity: usize,
    lost: *mut u64,
    locked: bool,
    buf: *const u8,
    size: usize,
) -> i32 {
    return_if!(lost.is_null(), -sys::EINVAL as i32);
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

// The single consumer owns tail. Only copy records covered by a published head.
unsafe fn drain_record(
    base: *const u8,
    capacity: usize,
    head: *const u64,
    tail: *mut u64,
    dst: *mut u8,
    cap: usize,
    len: &mut usize,
) -> i32 {
    let Some(ring) = Ring::new(base, tail, head, capacity) else {
        return -EINVAL as i32;
    };
    let t = load64(tail);
    let h = load64(head);
    let available = h.wrapping_sub(t);
    let corrupt = || {
        store64(tail, h);
        -5 // EIO
    };
    if h < t || available > capacity as u64 {
        return corrupt();
    }
    let header_size = core::mem::size_of::<perf::PerfHeader>();
    if available < header_size as u64 {
        return 0;
    }
    let (offset, remaining) = ring.span(t);
    let read = |out: *mut u8, n: usize| {
        let first = remaining.min(n);
        copy_nonoverlapping(base.add(offset), out, first);
        if first < n {
            copy_nonoverlapping(base, out.add(first), n - first)
        }
    };
    let mut header = core::mem::MaybeUninit::<perf::PerfHeader>::uninit();
    read(header.as_mut_ptr().cast(), header_size);
    let size = header.assume_init().size as usize;
    if size < header_size || size > capacity {
        return corrupt();
    }
    if size as u64 > available {
        return 0;
    }
    *len = size;
    if size > cap {
        return -sys::ENOSPC as i32;
    }
    read(dst, size);
    store64(tail, t + size as u64);
    1
}

/// Drain one software event into disjoint caller storage. Serialize consumers
/// with close. ENOSPC reports the required length without consuming the record.
/// # Safety
/// Keep the ring live and exclusively consumed. Supply a writable length and cap bytes of output.
#[no_mangle]
pub unsafe extern "C" fn bpftime_perf_event_drain(
    fd: i32,
    dst: *mut u8,
    cap: usize,
    len: *mut usize,
) -> i32 {
    let Some(len) = len.as_mut() else {
        return -EINVAL as i32;
    };
    *len = 0;
    let p = bpftime_perf_data(fd);
    if p.is_null() || (dst.is_null() && cap != 0) {
        return -EINVAL as i32;
    }
    if sys::atom8((&raw const (*p).ready).cast()).load(Acquire) == 0 {
        return 0;
    }
    let page = (*p).pagesize;
    let bytes = (*p).mapping.len;
    let base = segment::base().wrapping_add((*p).mapping.offset);
    if page < 1040
        || bytes <= page
        || !(base as usize).is_multiple_of(8)
        || !segment::bounds(base as u64, bytes as u64)
    {
        return -EINVAL as i32;
    }
    drain_record(
        base.add(page),
        bytes - page,
        base.add(1024).cast(),
        base.add(1032).cast(),
        dst,
        cap,
        len,
    )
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
    return_if!(
        slots.is_null()
            || !slots.is_aligned()
            || capacity > isize::MAX as usize / size_of::<AtomicI32>()
            || pid <= 0,
        false
    );
    let slots = core::slice::from_raw_parts(slots, capacity);
    let update = if insert {
        pid_set::add
    } else {
        pid_set::remove
    };
    update(slots, pid)
}
export!(fn bpftime_possible_cpus() -> i32 => platform::bpftime_possible_cpus());
export!(fn bpftime_get_current_cpu() -> i32 => platform::current_cpu(platform::tls()));
export!(fn my_sched_getcpu() -> i32 => platform::my_sched_getcpu());
#[no_mangle]
pub extern "C" fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = platform::tls();
    let b = t.cpu.get();
    return_if!((0..n).contains(&b), b);
    match platform::current_cpu(t) {
        c if (0..n).contains(&c) => c,
        _ => b.max(0) % n,
    }
}
export!(fn bpftime_vcpu_slot_count() -> i32 => platform::bpftime_vcpu_slot_count());
pub(crate) fn claim_or_get_async_slot() -> i32 {
    let t = platform::tls();
    return_if!(
        t.slot.get() < 0 && t.cpu.get() == platform::LAZY_UNSET,
        t.claim(platform::LAZY_UNSET)
    );
    t.slot.get()
}
unsafe fn matching_rules(name: Name, index: i32) -> impl Iterator<Item = (usize, u8)> {
    bpftime_async_ring()
        .as_ref()
        .into_iter()
        .flat_map(|r| r.rules.iter().take(r.rule_count as usize))
        .enumerate()
        .filter_map(move |(i, rule)| {
            rule.matches(name_bytes(name), index)
                .then_some((i, rule.nth))
        })
}
pub(crate) unsafe fn trigger(name: Name, index: i32) -> bool {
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
export!(fn bpftime_enter_bpf_exec(prefer_async_slot: bool) -> bool => platform::tls().enter(prefer_async_slot));
export!(fn bpftime_leave_bpf_exec() => platform::tls().leave());
#[no_mangle]
pub unsafe extern "C" fn bpftime_vcpu_override_enter(vcpu: i32, cpu: *mut i32, leased: *mut bool) {
    let t = platform::tls();
    write_out(cpu, t.cpu.get());
    write_out(leased, t.leased.get());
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
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod synthetic_tests {
    use super::*;
    use algorithms::{FSBASE, TLS_SET};
    use sys::task::{STACK, TASK};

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
type Resolver = Option<unsafe extern "C" fn(Name) -> Ptr>;
pub(crate) type Ptr = *mut c_void;
type Callback = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;
export!(fn bpftime_ufunc_value(tag: u32, bits: u64) -> u64 => ufunc::value(tag, bits));
export!(fn bpftime_ufunc_register_ufunc(id: u64, info: Ufunc) => ufunc::register(id, info));
#[no_mangle]
pub unsafe extern "C" fn bpftime_ufunc_resolve_from_info(f: Ufunc, resolve: Resolver) -> i32 {
    let Some(resolve) = resolve else { return -1 };
    ufunc::resolve(f, |name| resolve(name.as_ptr()))
}
#[no_mangle]
pub unsafe extern "C" fn __ebpf_call_find_ufunc_id(name: Name) -> i64 {
    return_if!(name.is_null(), -1);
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
record!(LogRing {
    head: AtomicU64,
    tail: AtomicU64,
    data: [AtomicU64; 8192]
});

// Caller-owned copy. Negative levels denote raw trace text.
record!(LogRecord {
    level: i32,
    len: u32,
    data: [u8; 1008]
});
static LOG_RING: AtomicPtr<LogRing> = AtomicPtr::new(null_mut());
// Pair unbind and the reader check with drain entry in a single total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(crate) unsafe fn bind_log_ring(ring: *mut LogRing) -> bool {
    LOG_RING.store(ring, Ordering::SeqCst);
    DRAINS.load(Ordering::SeqCst) == 0
}
#[no_mangle]
pub extern "C" fn bpftime_log_level(console: bool) -> i32 {
    for key in [c"SPDLOG_LEVEL", c"BPFTIME_LOG_LEVEL"] {
        if let Some(level) = env(key, |v| {
            v.filter(|s| !s.is_empty())
                .map(|s| logger::level(s, console))
        }) {
            return level;
        }
    }
    logger::level(b"", console)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_log_emit(level: i32, data: *const u8, len: usize) {
    return_if!(data.is_null());
    if let Some(ring) = LOG_RING.load(Ordering::Acquire).as_ref() {
        ring.push(
            level,
            core::slice::from_raw_parts(data, len.min(logger::MAX)),
        );
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_log_ring_drain(out: *mut LogRecord, capacity: usize) -> usize {
    return_if!(out.is_null() || capacity == 0, 0);
    DRAINS.fetch_add(1, Ordering::SeqCst);
    let n = LOG_RING.load(Ordering::SeqCst).as_ref().map_or(0, |ring| {
        let records = core::slice::from_raw_parts_mut(out.cast(), capacity.min(ring.slots()));
        ring.drain(records)
    });
    DRAINS.fetch_sub(1, Ordering::SeqCst);
    n
}
export!(unsafe fn bpftime_rs_shm_remove(name: Name) -> bool => session::file(name_bytes(name), sys::shm::unlink) == 0);
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_shm_status(name: Name) -> i32 {
    let (fd, _) = session::acquire(name_bytes(name), 3);
    return_if!(fd < 0, fd);
    sys::shm::close(fd)
}
export!(unsafe fn bpftime_rs_shm_exists(name: Name) -> bool => bpftime_rs_shm_status(name) == 0);
export!(fn bpftime_global_shm_is_initialized() -> bool => session::INITIALIZED.load(Acquire));

/// # Safety
/// Serialize initialization with environment changes and all other segment access.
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
/// # Safety
/// Finish all access to the segment before detaching it.
#[no_mangle]
pub unsafe extern "C" fn bpftime_destroy_global_shm() {
    detach_global_shm();
}
unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(null_mut()), false);
    if session::INITIALIZED.swap(false, AcqRel) {
        storage::gpu_before_unmap();
        segment::close_session();
    }
    true
}
/// # Safety
/// Own the named segment and serialize removal with initialization.
#[no_mangle]
pub unsafe extern "C" fn bpftime_remove_global_shm() {
    bpftime_rs_shm_remove(shm_name());
}
pub(crate) unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    CStr::from_ptr(p).to_bytes()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_lifecycle_lock(name: Name, reader: bool) -> i32 {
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

// The native variant is constructed once, after validation and fd reservation.
#[derive(Default)]
pub(crate) struct HandlerInit {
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
            slot: -1,
            ..Self::default()
        }
    }
    unsafe fn install(self, fd: i32) -> i32 {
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
pub unsafe extern "C" fn bpftime_progs_create(
    fd: i32,
    code: *const u8,
    n: usize,
    name: Name,
    ty: i32,
) -> i32 {
    return_if!(
        n == 0 || crate::prog::instruction_bytes(code, n).is_none(),
        -EINVAL as i32
    );
    return_if!(name_bytes(name).len() >= 40, -sys::ENAMETOOLONG);
    HandlerInit {
        ty,
        payload: code,
        aux: n,
        name,
        ..HandlerInit::new(3)
    }
    .install(fd)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_maps_dup(old: i32, new: i32) -> i32 {
    return_if!(old == new && new >= 0, -EINVAL as i32);
    return_if!(bpftime_is_map_fd(old) == 0, -sys::EBADF);
    HandlerInit {
        id: old,
        slot: new,
        ..HandlerInit::new(1)
    }
    .install(new)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 {
    let args = args.cast::<u32>();
    return_if!(args.is_null(), -EINVAL as i32);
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
    .install(fd)
}
/// # Safety
/// Keep both parents live and pass null or a readable cookie.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_attach_link(
    fd: i32,
    perf: i32,
    prog: i32,
    cookie: *const u64,
    owner: i32,
) -> i32 {
    return_if!(
        bpftime_is_prog_fd(prog) == 0 || bpftime_is_perf_event_fd(perf) == 0,
        -sys::ENOENT as i32
    );
    HandlerInit {
        ty: prog,
        id: perf,
        slot: owner,
        payload: cookie.cast(),
        ..HandlerInit::new(2)
    }
    .install(fd)
}
export!(unsafe fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 => bpftime_rs_attach_link(-1, perf, prog, null_mut(), 0));
unsafe fn event(
    fd: i32,
    (ty, id): (i32, i32),
    name: Name,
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
            .install(fd)
        },
        |idx| {
            spill(null_mut(), idx);
        },
    )
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_probe(
    _p: *mut u8,
    fd: i32,
    pid: i32,
    name: Name,
    value: u64,
    ty: i32,
    aux: usize,
) -> i32 {
    let rc = event(fd, (ty, pid), name, value, aux, false);
    if let Some(ring) = LOG_RING
        .load(Acquire)
        .as_ref()
        .filter(|_| rc >= 0 && matches!(ty, 6 | 7))
    {
        log_named(
            ring,
            2,
            c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx",
            name,
            value,
        );
    }
    rc
}
export!(unsafe fn bpftime_uprobe_create(fd: i32, pid: i32, name: Name, value: u64,
    ret: bool, aux: usize) -> i32 =>
    bpftime_rs_probe(null_mut(), fd, pid, name, value, 6 + ret as i32, aux));
export!(unsafe fn bpftime_kprobe_create(fd: i32, name: Name, value: u64, ret: bool, aux: usize) -> i32 =>
    bpftime_rs_probe(null_mut(), fd, 0, name, value, 8 + ret as i32, aux));
export!(unsafe fn bpftime_add_ureplace_or_override(fd: i32, pid: i32, name: Name,
    offset: u64, replace: bool) -> i32 =>
    bpftime_rs_probe(null_mut(), fd, pid, name, offset, 1008 + replace as i32, 0));
export!(unsafe fn bpftime_add_custom_perf_event(ty: i32, name: Name) -> i32 => event(-1, (ty, 0), name, 0, 0, true));

/// # Safety
/// Keep the segment live and pass a terminated module name.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rocm_attach_create(fd: i32, name: Name, ret: bool) -> i32 {
    let mut buf = [0u8; 2048];
    let prefix: &[u8] = if ret { b"rocm:exit:" } else { b"rocm:entry:" };
    let name = name_bytes(name);
    return_if!(name.len() >= buf.len() - prefix.len(), -sys::ENAMETOOLONG);
    for (out, &b) in buf.iter_mut().zip(prefix.iter().chain(name)) {
        *out = b;
    }
    event(fd, (1018, 0), buf.as_ptr().cast(), 0, 0, true)
}
export!(unsafe fn bpftime_tracepoint_create(fd: i32, pid: i32, id: i32) -> i32 =>
    event(fd, (2, pid), null_mut(), id as u64, 0, false));
export!(unsafe fn bpftime_add_software_perf_event_at(fd: i32, cpu: i32, sample: i32, config: i64) -> i32 =>
    event(fd, (1, cpu), null_mut(), config as u64, sample as usize, false));
export!(unsafe fn bpftime_add_software_perf_event(cpu: i32, sample: i32, config: i64) -> i32 =>
    bpftime_add_software_perf_event_at(-1, cpu, sample, config));
export!(unsafe fn bpftime_is_map_fd(fd: i32) -> i32 => get(fd, 1).is_some() as i32);
export!(unsafe fn bpftime_is_prog_fd(fd: i32) -> i32 => get(fd, 3).is_some() as i32);
export!(unsafe fn bpftime_is_perf_event_fd(fd: i32) -> i32 => get(fd, 4).is_some() as i32);
export!(unsafe fn bpftime_is_ringbuf_map(fd: i32) -> i32 => (get(fd, 1).map_or(-1, |h| h.ty) == 27) as i32);
export!(unsafe fn bpftime_is_array_map(fd: i32) -> i32 => (get(fd, 1).map_or(-1, |h| h.ty) == 2) as i32);
export!(unsafe fn bpftime_is_prog_array(fd: i32) -> i32 => (get(fd, 1).map_or(-1, |h| h.ty) == 3) as i32);
#[no_mangle]
pub extern "C" fn bpftime_translate_shared_map_type_to_kernel_map_type(ty: i32) -> i32 {
    match ty {
        1504 => 2,
        _ => ty,
    }
}
export!(unsafe fn bpftime_map_lookup_elem(fd: i32, k: *const u8) -> *const u8 => bpftime_map_lookup_elem_with_origin(fd, k, true));
export!(unsafe fn bpftime_map_update_elem(fd: i32, k: *const u8, v: *const u8, flags: u64) -> i64 =>
    bpftime_map_update_elem_with_origin(fd, k, v, flags, true));
export!(unsafe fn bpftime_map_delete_elem(fd: i32, k: *const u8) -> i64 => bpftime_map_delete_elem_with_origin(fd, k, true));
unsafe extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    get(fd as i32, 1).map_or(u64::MAX, |_| fd as u64)
}
#[no_mangle]
pub unsafe extern "C" fn map_val(map: u64) -> u64 {
    // Keep the large relocation scratch off the common stack frame.
    #[inline(never)]
    unsafe fn first<const N: usize>(fd: i32) -> u64 {
        let mut key = [0u64; N];
        let p = key.as_mut_ptr().cast();
        return_if!(bpftime_map_get_next_key(fd, core::ptr::null(), p) < 0, 0);
        bpftime_map_lookup_elem_with_origin(fd, p, false) as u64
    }
    match get(map as i32, 1).map_or(0, |h| h.attr.key_size) {
        0..=512 => first::<64>(map as i32),
        513..=4096 => first::<512>(map as i32),
        _ => 0,
    }
}
#[repr(C)]
pub(crate) struct RingView {
    data: *mut u8,
    tail: *mut u64,
    head: *mut u64,
    cap: u32,
    lock: *const ShmLock,
}
export!(unsafe fn bpftime_ringbuf_reserve(fd: i32, size: u64) -> *mut u8 => bpftime_ring_reserve(fd, size, null_mut()));
export!(unsafe fn bpftime_get_ringbuf_consumer_page(fd: i32) -> *mut u8 => ring_view(fd).tail.cast());
export!(unsafe fn bpftime_get_ringbuf_producer_page(fd: i32) -> *mut u8 => ring_view(fd).head.cast());
unsafe fn set_enabled(fd: i32, value: bool) -> i32 {
    let enabled = get(fd, 4).map_or(null_mut(), |h| (&raw const h.enabled).cast_mut());
    return_if!(enabled.is_null(), -sys::ENOENT as i32);
    perf_set_enabled(enabled, value)
}
export!(unsafe fn bpftime_perf_event_enable(fd: i32) -> i32 => set_enabled(fd, true));
export!(unsafe fn bpftime_perf_event_disable(fd: i32) -> i32 => set_enabled(fd, false));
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
    return_if!(bpftime_is_map_fd(fd) == 0, 0);
    let mut i = bpftime_next_live(0);
    while i >= 0 {
        return_if!(
            program(i, -1)
                .is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd)),
            1
        );
        i = bpftime_next_live(i + 1);
    }
    0
}
fn handoff(guard: Option<ShmLockGuard<'_>>) -> bool {
    guard.map(core::mem::forget).is_some()
}
export!(unsafe fn bpftime_shm_lock_init(m: *const ShmLock) -> bool => (*m).init());
export!(unsafe fn bpftime_shm_lock_destroy(m: *const ShmLock) => (*m).destroy());
export!(unsafe fn bpftime_shm_lock_is_ready(m: *const ShmLock) -> bool => (*m).ready());
export!(unsafe fn bpftime_shm_lock_acquire(m: *const ShmLock, blocking: bool) -> i32 =>
    (*m).acquire(blocking) .map(core::mem::forget) .err() .unwrap_or(0));
export!(unsafe fn bpftime_shm_lock_try_acquire(m: *const ShmLock) -> bool => handoff((*m).take(false)));
export!(unsafe fn bpftime_shm_lock_try_acquire_bounded(m: *const ShmLock, n: u32) -> bool => handoff((*m).try_lock_bounded(n)));
export!(unsafe fn bpftime_shm_lock_release(m: *const ShmLock) => (*m).release());
unsafe fn locks<'a>(p: *const ShmLock, n: i32) -> &'a [ShmLock] {
    if p.is_null() || n <= 0 {
        &[]
    } else {
        core::slice::from_raw_parts(p, n as usize)
    }
}
export!(unsafe fn bpftime_shm_lock_try_lease_slot(p: *const ShmLock, n: i32, cpu: i32) -> i32 =>
    lock::try_lease_slot(locks(p, n), cpu));
export!(unsafe fn bpftime_shm_lock_release_slot(p: *const ShmLock, n: i32, slot: i32) =>
    lock::release_slot(locks(p, n), slot, |m| m.release()));
export!(fn bpftime_shm_lock_trylock_skips() -> u64 => lock::SHM_TRYLOCK_SKIPS.load(core::sync::atomic::Ordering::Relaxed));
record!(AsyncRule {
    is_index: bool,
    prog_index: i32,
    nth: u8,
    pattern: [c_char; 32]
});
export!(unsafe fn bpftime_rs_rules(spec: Name, out: *mut AsyncRule, n: u32) -> u32 =>
    session::rules(name_bytes(spec)) .take(n as usize) .enumerate() .map(|(i, r)| out.add(i).write(r)) .count() as u32);
export!(unsafe fn bpftime_rs_drop_targets(head: *const u8) => sys::tail::drop_targets(head.cast()));
record!(AsyncFrame {
    ready: core::sync::atomic::AtomicU8,
    executing: core::sync::atomic::AtomicU8,
    tail_call_depth: u8,
    has_cookie: u8,
    target_prog_fd: i32,
    pid: i32,
    tid: i32,
    ctx_len: u32,
    stack_len: u32,
    comm: [c_char; 16],
    fsbase: u64,
    stack_rsp: usize,
    ktime_ns: u64,
    attach_cookie: u64,
    func_ip: u64,
    ctx_buf: [u8; 320],
});
unsafe extern "C" fn after_fork() {
    CACHED_PID = getpid();
    sys::task::after_fork();
    if let Some(k) = kernel() {
        (k.after_fork)();
    }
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
    after_fork: unsafe extern "C" fn(),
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
    return_if!(!get(fd, 1).is_some_and(|h| h.ty == 1004), -EINVAL as i32);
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
    FORK_STATUS = pthread_atfork(0, 0, after_fork);
}
static mut CACHED_PID: i32 = 0;
export!(unsafe fn bpftime_tls_state() -> *mut HelperTls => tls());
export!(unsafe fn bpftime_capacity() -> usize => segment::table().len());
export!(unsafe fn bpftime_in_shm(p: Ptr) -> bool => p.cast() != segment::base() && segment::bounds(p as u64, 1));
#[no_mangle]
pub unsafe extern "C" fn bpftime_state_mapping(size: *mut usize) -> Ptr {
    let (Some(h), Some(size)) = (segment::header(), size.as_mut()) else {
        return null_mut();
    };
    *size = h.size;
    segment::base().cast()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ready(fd: i32) -> bool {
    if let Some(sw) = bpftime_perf_data(fd).as_ref() {
        if !sys::atom8((&raw const sw.ready).cast_mut().cast())
            .load(Acquire)
            .eq(&0)
        {
            let b = segment::base().wrapping_add(sw.mapping.offset);
            return perf_ring_has_data(b.add(1024), b.add(1032));
        }
        return false;
    }
    ringbuf_has_data(fd)
}
export!(unsafe fn bpftime_release_fd(fd: i32) => release(fd));
export!(fn bpftime_created() -> bool => segment::created());

#[cfg(test)]
#[path = "tests/runtime.rs"]
mod tests;
