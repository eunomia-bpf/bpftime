// SPDX-License-Identifier: MIT
//! Runtime operations and the subset exported to native callers.
//!
//! # Safety
//! For unsafe operations, keep the shared session mapped and the referenced
//! handles live. Pointers must cover the specified sizes, strings must be
//! terminated, and output buffers must be writable. Registered callbacks and
//! their contexts must remain valid until deregistration and quiescence.
use crate::logger;
use crate::map::lpm_trie::Header as Trie;
use crate::prog::audit::{self, Insn};
use crate::prog::{instruction_bytes, ufunc};
use crate::shm::lock::{self, ShmLock};
use crate::shm::ring::{Ring, Wrap};
use crate::shm::{self, handler_manager, pid_set, segment, session};
use crate::sys;
const INVALID: i32 = -EINVAL as i32;
const MISSING: i32 = -sys::ENOENT as i32;
use crate::sys::platform;
use crate::sys::{fail, load32, load64, store32, store64, EINVAL};
use crate::{
    map::{
        array, bloom_filter, dispatch, hash, perf, queue,
        ringbuf::{self, BUSY, DISCARD, HEADER},
        stack_trace, Data, Key,
    },
    prog::helpers::{self, algorithms},
};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::{copy, copy_nonoverlapping, null_mut};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
pub(crate) use storage::scratch;
pub(crate) struct AttachRegistry {
    pub len: AtomicU32,
    pub types: [AtomicU32; 64],
    pub backends: [AtomicU32; 64],
}
#[path = "attach/owner.rs"]
mod owner;
pub use owner::*;
record!(BootstrapConfig {
    global_shm_name: [c_char; 256],
    allow_process: [c_char; 1024],
    deny_process: [c_char; 1024],
    log_output: [c_char; 1024],
    host_procfs: [c_char; 1024],
    has_log_output: bool,
    enable_agent_ipc: bool,
    go_seccomp: bool,
    invalid_process_filter: bool,
});
// Standalone offsets leave unknown pid and tgid outside the task image.
const DEFAULT_TP: u64 = if cfg!(target_arch = "x86_64") {
    0x14d0
} else {
    0x8c0
};
record!(RuntimeConfig {
    probe_read_window_bytes: u32 = 512,
    probe_read_lookbehind_bytes: u32 = 64,
    debug: bool = false,
    jit_enabled: bool = true,
    enable_kernel_helper_group: bool = true,
    enable_ufunc_helper_group: bool = false,
    enable_shm_maps_helper_group: bool = true,
    verifier_mode: u32 = 0,
    allow_non_buildin_map_types: bool = false,
    enable_frida_fuzzy_backtracer: bool = false,
    shm_memory_size: i32 = 50,
    max_fd_count: usize = 6144,
    logger_output_path: [c_char; 1024] = [0; 1024],
    vm_name: [c_char; 128] = [0; 128],
    enable_gpu_gdrcopy: bool = false,
    gpu_gdrcopy_max_per_key_bytes: u64 = 4096,
    map_gpu_thread_count: u64 = 0,
    has_map_gpu_thread_count: bool = false,
    async_tail_call_rules: [c_char; 256] = [0; 256],
    async_tail_call_queue_size: u32 = 128,
    async_tail_call_stack_size: u32 = 16384,
    task_offsets: u64 = 0xffff_ffff_0000_1000 | (DEFAULT_TP << 16),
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
pub use crate::config::{apply as apply_config, bootstrap};
export!(unsafe fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig =>
    crate::config::defaults(name_bytes(vm), name_bytes(log)));
record!(QueueStackMap {
    is_stack: bool, value_size: u32, max_entries: u32, data: *mut u8, state: *mut u64,
});
record!(BloomFilter {
    value_size: u32, nr_hashes: u32, seed: u32, bit_mask: u32, algo: u8, bits: *mut u8,
});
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
}
#[path = "shm/async_ring.rs"]
mod async_ring;
#[path = "handler/storage.rs"]
mod storage;
#[path = "handler/table.rs"]
mod table;
pub use async_ring::*;
pub use hash::{hash_bytes, next_prime as hash_next_prime};
pub use storage::*;
pub use table::*;
impl MapPlan {
    unsafe fn cpu_lookup(&self, d: Data, k: Key, cpu: u32, err: *mut i32) -> Data {
        return_if!(d.is_null() || k.is_null(), fail(err, -sys::ENOENT));
        return_if!(cpu >= self.slots, fail(err, -EINVAL));
        let base = hash::lookup(d, k, null_mut(), true);
        return_if!(base.is_null(), fail(err, -sys::ENOENT));
        // Map creation checked the full slot count and stride product.
        base.wrapping_add(cpu as usize * array::stride(self.size))
    }
}
record!(StackBounds {
    lo: usize,
    hi: usize
});
#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use helpers::identity;
    pub(super) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        use sys::helpers::X86;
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
            let args = [*fd as usize, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0];
            match unsafe { sys::raw(read, args) } {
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
        let before = unsafe { *sys::errno() };
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = unsafe { *sys::errno() };
        assert!(missing.is_none());
        assert_eq!(before, after);
    }
    pub(super) fn host_identity(bytes: &[u8], id: u64) -> u64 {
        CStr::from_bytes_until_nul(bytes)
            .ok()
            .filter(|p| !p.is_empty())
            .map_or(id, |p| identity::translate(p.to_bytes(), id))
    }
    pub(super) extern "C" fn cgroup_id(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        identity::cgroup(unsafe { FORK_STATUS } == 0)
    }
}
// Private VM adapters have five registers. Only the VM or a caller supplying
// verified register values may enter them, even when a pointer is encoded as u64.
macro_rules! vm_helper {
    ($vis:vis $name:ident($a:tt, $b:tt, $c:tt, $d:tt, $e:tt) => $body:expr) => {
        $vis unsafe extern "C" fn $name($a: u64, $b: u64, $c: u64, $d: u64, $e: u64) -> u64 {
            $body
        }
    };
}
vm_helper!(get_ns_current_pid_tgid(_dev, _ino, dst, size, _) => {
    // The verifier supplies a writable output buffer. An invalid size or
    // namespace clears it, including on platforms without PID namespaces.
    return_if!(dst == 0 || !valid_buffer(dst, size), -EINVAL as u64);
    #[cfg(target_os = "linux")]
    if size == 8 && helpers::identity::own_namespace(_dev, _ino) {
        let id = local_identity();
        (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]);
        return 0;
    }
    core::ptr::write_bytes(dst as *mut u8, 0, size as usize);
    #[cfg(target_os="macos")]
    return_if!(size==8,-sys::EOPNOTSUPP as u64);
    INVALID as u64
});
extern "C" {
    fn getuid() -> u32;
    fn getgid() -> u32;
}
pub fn clock(id: i32) -> u64 {
    sys::helpers::clock(id).unwrap_or(0)
}
fn monotonic() -> u64 {
    clock(algorithms::MONOTONIC)
}
extern "C" fn ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    #[cfg(target_os = "linux")]
    return sys::helpers::clock(7).unwrap_or_else(monotonic);
    #[cfg(target_os = "macos")]
    monotonic()
}
vm_helper!(get_current_uid_gid(_, _, _, _, _) => (u64::from(getgid()) << 32) | u64::from(getuid()));
vm_helper!(get_smp_processor_id(_, _, _, _, _) => my_sched_getcpu().max(0) as u64);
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
unsafe extern "C" fn csum_diff(from: Key, from_size: i32, to: Key, to_size: i32, seed: i32) -> i64 {
    return_if!((from_size | to_size) & 3 != 0, -sys::EINVAL);
    let words = |p: Key, size: i32| {
        let n = if p.is_null() { 0 } else { size.max(0) / 2 } as usize;
        (0..n).map(move |i| p.cast::<u16>().add(i).read_unaligned())
    };
    algorithms::checksum(
        seed,
        words(from, from_size).map(|v| !v).chain(words(to, to_size)),
    )
}
unsafe extern "C" fn strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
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
    let direct = || probe_copy(0, dst, src, size, false);
    return_if!(generation == 0 || config == 1, direct());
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
        let got = transfer(local_pid(), &local, remote, false);
        if got >= end {
            copy_nonoverlapping(dst as *const u8, (base + behind) as *mut u8, size);
        }
        got
    })
    .unwrap_or_else(direct)
}

unsafe fn probe_string(dst: usize, size: usize, src: usize, exact: bool, checked: bool) -> i64 {
    if dst < 4096 || !valid_buffer(dst as u64, size as u64) || synthetic(dst) {
        return -EFAULT;
    }
    // Check for NUL before crossing even the shortest synthetic window.
    let stub = synthetic(src);
    let page = if stub { algorithms::STUB_SIZE } else { 4096 };
    algorithms::probe_string(
        size,
        src,
        page,
        |addr, buf| {
            let to = buf.as_mut_ptr() as usize;
            if stub {
                synthetic_read(to, buf.len(), addr, false) == 0
            } else if exact {
                probe_copy(0, to, addr, buf.len(), false) == 0
            } else {
                probe(to, buf.len(), addr) == 0
            }
        },
        |i, buf| {
            let src = buf.as_ptr() as usize;
            return_if!(checked, probe_copy(0, dst + i, src, buf.len(), true) == 0);
            // Unchecked builds still read remote samples through the kernel.
            copy_nonoverlapping(buf.as_ptr(), (dst + i) as *mut u8, buf.len());
            true
        },
    )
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
    let nr = if crate::sys::helpers::X86 { 267 } else { 78 }; // readlinkat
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
    return_if!(!valid_buffer(fmt, limit), -EINVAL);
    return_if!(!trace && !valid_buffer(dst, size), -EINVAL);
    return_if!(len > 96 || !len.is_multiple_of(8), -EINVAL);
    return_if!(!valid_buffer(data, len), -EINVAL);
    // Finish reading all inputs before touching a possibly overlapping destination.
    // Only oversized, non-aliasing output needs a second pass.
    let cap = (size as usize).saturating_sub(1);
    let overlaps = |p: u64, n: u64| {
        n != 0 && size != 0 && p < dst.saturating_add(size) && dst < p.saturating_add(n)
    };
    let mut out = buf.as_mut_ptr();
    let mut available = buf.len();
    loop {
        let mut used = 0usize;
        let mut alias = overlaps(data, len);
        let mut end = 0;
        let bytes = (0..limit).map(|i| {
            end = i + 1;
            *((fmt + i) as *const u8)
        });
        let args = (0..len / 8).map(|i| (data as *const u64).add(i as usize).read_unaligned());
        let string = |arg: u64, buf: &mut [u8]| {
            let p = buf.as_mut_ptr() as usize;
            let n = if trace {
                probe_string(p, buf.len(), arg as usize, true, false)
            } else {
                bpf_probe_read_str(p, buf.len(), arg, 0, 0)
            };
            alias |= n > 0 && overlaps(arg, n as u64);
            (n - 1).max(0) as usize
        };
        if let Err(e) = helpers::render(bytes, args, trace, string, |b, n| {
            if used < available {
                out.add(used).write_bytes(b, n.min(available - used));
            }
            used = used.saturating_add(n);
        }) {
            return e;
        }
        if trace {
            return_if!(used > logger::MAX, -sys::ENOSPC);
            log_emit(-1, buf.get(..used).unwrap_or_default());
            return used as i64;
        }
        if size != 0 {
            let dst = dst as *mut u8;
            if out != dst {
                if used.min(cap) > available {
                    return_if!(alias || overlaps(fmt, end), -EINVAL);
                    out = dst;
                    available = cap;
                    continue;
                }
                copy_nonoverlapping(out, dst, used.min(cap));
            }
            dst.add(used.min(cap)).write(0);
        }
        return used as i64 + 1;
    }
}
vm_helper!(pub trace_printk(fmt, size, a, b, c) =>
    trace_vprintk(fmt, size, [a, b, c].as_ptr() as u64, 24));
unsafe extern "C" fn trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    format_output(0, size, fmt, data, len, true) as u64
}
unsafe extern "C" fn snprintf(dst: u64, size: u64, fmt: u64, data: u64, len: u64) -> u64 {
    format_output(dst, size, fmt, data, len, false) as u64
}
use algorithms::EFAULT;
use helpers::valid_buffer;
#[cfg(target_os = "linux")]
use sys::helpers::transfer;
use sys::helpers::{probe_copy, tls};

record!(PerfSample {
    pid: i32, tid: i32, fsbase: u64, stack_rsp: usize, stack_data: *const u8, stack_len: usize, comm: Name, ktime_ns: u64,
    has_cookie: bool, attach_cookie: u64, func_ip: u64,
});
record!(HelperTls {
    sample: *const PerfSample, host: u64, local: u64, random: u64, depth: u32, pushing: bool, cache: *mut *const u8,
    window: ProbeWindow, stack: StackBounds, scratch: i32, iter: *mut u8,
});
extern "C" {
    fn getpid() -> i32;
}
#[cfg(target_os = "linux")]
pub use crate::prog::iter::{Seq, CAP};
#[cfg(target_os = "linux")]
const EOVERFLOW: i64 = 75;

#[cfg(target_os = "linux")]
unsafe fn active_seq(seq: u64) -> Result<*mut Seq, i64> {
    let p = (*tls()).iter;
    if p.is_null() {
        Err(-sys::EOPNOTSUPP)
    } else if seq != p as u64 {
        Err(-EINVAL)
    } else {
        Ok(p.cast())
    }
}

unsafe extern "C" fn seq_write(seq: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        let s = match active_seq(seq) {
            Ok(p) => p,
            Err(e) => return e as u64,
        };
        if len == 0 {
            return 0;
        }
        if len as usize > CAP.saturating_sub((*s).used) {
            return -EOVERFLOW as u64;
        }
        if !valid_buffer(data, len) {
            return -EINVAL as u64;
        }
        if probe_copy(
            0,
            (*s).out.add((*s).used) as usize,
            data as usize,
            len as usize,
            false,
        ) != 0
        {
            return -EFAULT as u64;
        }
        (*s).used += len as usize;
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (seq, data, len);
        -sys::EOPNOTSUPP as u64
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn seq_printf(seq: u64, fmt: u64, size: u64, data: u64, len: u64) -> i64 {
    let s = match active_seq(seq) {
        Ok(p) => p,
        Err(e) => return e,
    };
    return_if!(
        size == 0 || !valid_buffer(fmt, size) || len > 96 || !len.is_multiple_of(8),
        -EINVAL
    );
    // Snapshot format and arguments before parsing, even for a mutable source.
    let mut args = [0u64; 12];
    if len != 0
        && probe_copy(
            0,
            args.as_mut_ptr() as usize,
            data as usize,
            len as usize,
            false,
        ) != 0
    {
        return -EFAULT;
    }
    let mut short = [0u8; 1024];
    let size = size as usize;
    let large = size > short.len();
    let text = if large {
        owner::local::<u8>(size)
    } else {
        short.as_mut_ptr()
    };
    return_if!(text.is_null(), -sys::ENOMEM);
    let remaining = CAP.saturating_sub((*s).used);
    let n = if probe_copy(0, text as usize, fmt as usize, size, false) != 0 {
        -EFAULT
    } else if *text.add(size - 1) != 0 {
        -EINVAL
    } else {
        format_output(
            (*s).out.add((*s).used) as u64,
            remaining as u64 + 1,
            text as u64,
            args.as_ptr() as u64,
            len,
            false,
        )
    };
    if large {
        sys::shm::munmap(text, size);
    }
    if n < 0 {
        return n;
    }
    if n as usize > remaining + 1 {
        return -EOVERFLOW;
    }
    (*s).used += (n as usize).saturating_sub(1);
    0
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn copy_from_user_task(
    dst: usize,
    n: u32,
    src: usize,
    task: usize,
    flags: u64,
) -> i64 {
    let n = n as usize;
    let Some(s) = (*tls()).iter.cast::<Seq>().as_ref() else {
        return -sys::EOPNOTSUPP;
    };
    if flags != 0 || task == 0 || task != s.task as usize || !valid_buffer(dst as u64, n as u64) {
        return -EINVAL;
    }
    let tid = s.task.add(s.pid_offset).cast::<i32>().read_unaligned();
    if tid <= 0 || tid != s.tid {
        return -EINVAL;
    }
    if n == 0 {
        return 0;
    }
    if probe_copy(tid, dst, src, n, false) != 0 {
        // A failed read may also mean the destination is inaccessible.
        let zeros = [0u8; 512];
        for offset in (0..n).step_by(zeros.len()) {
            let len = (n - offset).min(zeros.len());
            if probe_copy(0, dst + offset, zeros.as_ptr() as usize, len, true) != 0 {
                break;
            }
        }
        return -EFAULT;
    }
    0
}

#[cfg(target_os = "linux")]
#[test]
fn iter_helpers_require_the_active_record() {
    unsafe {
        let write = |seq, data, len| seq_write(seq, data, len, 0, 0);
        let t = tls();
        let mut task = getpid();
        let mut buf = [0x55u8; 8];
        let dst = buf.as_mut_ptr() as usize;
        let mut s = Seq {
            out: buf.as_mut_ptr(),
            used: 0,
            task: (&raw mut task).cast(),
            tid: task,
            pid_offset: 0,
        };
        let seq = &raw mut s as u64;
        assert_eq!(write(seq, 0, 0) as i64, -sys::EOPNOTSUPP);
        (*t).iter = seq as *mut u8;
        let data = b"abc".as_ptr() as u64;
        assert_eq!(write(1, data, 3) as i64, -EINVAL);
        assert_eq!(write(seq, 0, 0), 0);
        assert_eq!(write(seq, 1, 3) as i64, -EFAULT);
        assert_eq!(seq_printf(seq, 1, 4, 0, 0), -EFAULT);
        assert_eq!(write(seq, data, 3), 0);
        assert_eq!(write(seq, data, CAP as u64) as i64, -EOVERFLOW);
        assert_eq!(s.used, 3);
        assert_eq!(&buf, b"abcUUUUU");
        let ptr = s.task as usize;
        assert_eq!(copy_from_user_task(dst, 8, 1, ptr + 1, 0), -EINVAL);
        assert_eq!(copy_from_user_task(dst, 8, 1, ptr, 1), -EINVAL);
        let before = *sys::errno();
        assert_eq!(copy_from_user_task(dst, 8, 1, ptr, 0), -EFAULT);
        assert_eq!(*sys::errno(), before);
        assert_eq!(buf, [0; 8]);
        (*t).iter = null_mut();
    }
}
#[cfg(target_os = "linux")]
pub unsafe fn iter_release(p: *mut ProgState) {
    destroy_program(p.cast())
}

#[cfg(target_os = "linux")]
pub unsafe fn iter_exec(p: *mut ProgState, ctx: Ptr, seq: *mut Seq) -> i32 {
    let t = tls();
    let saved = ((*t).sample, (*t).iter);
    // An iterator runs in the collector. Only copy_from_user_task reads the target.
    (*t).sample = core::ptr::null();
    (*t).iter = seq.cast();
    let rc = bpftime_rs_exec(p, ctx, 16, &mut 0, false, null_mut());
    ((*t).sample, (*t).iter) = saved;
    rc
}
unsafe extern "C" fn get_prandom_u32() -> u64 {
    let state = &raw mut (*tls()).random;
    let seed = match *state {
        0 => prng_seed(state),
        s => s,
    };
    let (next, value) = algorithms::prandom(seed);
    *state = next;
    value as u64
}
vm_helper!(ktime_get_ns(_, _, _, _, _) => sample_clock(monotonic));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(ktime_get_coarse_ns(_, _, _, _, _) => sample_clock(|| clock(6)));
unsafe fn sample() -> Option<&'static PerfSample> {
    (*tls()).sample.as_ref()
}
unsafe fn sample_clock(clock: impl FnOnce() -> u64) -> u64 {
    sample()
        .map(|s| s.ktime_ns)
        .filter(|&ns| ns != 0)
        .unwrap_or_else(clock)
}
vm_helper!(ktime_get_tai_ns(_, _, _, _, _) => clock(if cfg!(target_os = "linux") { 11 } else { 0 }));
pub(crate) fn local_pid() -> i32 {
    unsafe { (local_identity() >> 32) as i32 }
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
vm_helper!(get_current_pid_tgid(_,_,_,_,_) => identity());
#[inline(always)]
pub unsafe fn identity() -> u64 {
    let t = tls();
    if let Some(s) = (*t).sample.as_ref().filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    return_if!((*t).host != 0, (*t).host);
    cold_identity(t)
}
// Preserve namespace translation without the sample or notification worker's host override.
pub(crate) fn live_identity() -> u64 {
    let id = unsafe { local_identity() };
    #[cfg(target_os = "linux")]
    let id = unsafe {
        let root = &raw const (*agent_config()).host_procfs;
        procfs::host_identity(&*root.cast::<[u8; 1024]>(), id)
    };
    id
}
#[cold]
#[inline(never)]
unsafe fn cold_identity(t: *mut HelperTls) -> u64 {
    let id = live_identity();
    if FORK_STATUS == 0 {
        (*t).host = id;
    }
    id
}
pub use sys::task::{current as current_task, tp_offset};
vm_helper!(get_current_task(_,_,_,_,_) => current_task());

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
static COMM: AtomicPtr<c_char> = AtomicPtr::new(null_mut());
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    static mut PATH: [c_char; 4097] = [0; 4097];
    let path = (&raw mut PATH).cast();
    let mut name = sample().map_or(null_mut(), |s| s.comm.cast_mut());
    return_if!(dst.is_null(), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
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
vm_helper!(get_current_comm(dst,n,_,_,_) => comm(dst as *mut c_char,n as usize) as u64);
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
    sys::task::SUPPORTED
        && (src >= 0xffff_0000_0000_0000 || sys::task::offset(src) < sys::task::SIZE)
}

#[inline(never)]
unsafe fn synthetic_read(dst: usize, n: usize, src: usize, checked: bool) -> i64 {
    use sys::task::SIZE;
    return_if!(dst < 4096 || synthetic(dst), -EFAULT);
    let start = sys::task::offset(src);
    if start < SIZE {
        return_if!(n > SIZE - start, -EFAULT);
        let mut buf = [0; 256];
        for i in (0..n).step_by(buf.len()) {
            let len = (n - i).min(buf.len());
            return_if!(!sys::task::read(src + i, len, &mut buf), -EFAULT);
            let rc = read_memory(0, dst + i, buf.as_ptr() as usize, len, checked);
            return_if!(rc != 0, rc);
        }
        return 0;
    }
    let stub = algorithms::tp_stub(src, tp_offset() as u32);
    let (offset, bytes) = some_or_return!(stub, -EFAULT);
    return_if!(n > algorithms::STUB_SIZE - offset, -EFAULT);
    let mut stub = [0u8; algorithms::STUB_SIZE];
    stub[..8].copy_from_slice(&bytes);
    let data = stub.as_ptr().add(offset);
    read_memory(0, dst, data as usize, n, checked)
}
unsafe fn read_memory(pid: i32, dst: usize, src: usize, n: usize, checked: bool) -> i64 {
    return_if!(checked || pid != 0, probe_copy(pid, dst, src, n, false));
    copy(src as *const u8, dst as *mut u8, n);
    0
}
fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}
pub unsafe fn probe(dst: usize, n: usize, src: usize) -> i64 {
    return_if!(n == 0, 0);
    let invalid = |addr: usize| !valid_buffer(addr as u64, n as u64);
    return_if!(invalid(dst) || invalid(src), -EFAULT);
    if synthetic(src) {
        return synthetic_read(dst, n, src, check_destination());
    }
    if !(*tls()).iter.is_null() {
        return probe_copy(0, dst, src, n, false);
    }
    #[cfg(target_os = "linux")]
    let (pid, src) = {
        // The shared zero stack stays local even during remote replay.
        let stack = sys::task::ZERO_STACK.as_ptr() as usize;
        if helpers::contains(stack, sys::task::SIZE, src, n) {
            return read_memory(0, dst, src, n, check_destination());
        }
        let t = tls();
        match sample() {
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
    read_memory(pid, dst, src, n, checked_read())
}
vm_helper!(probe_read(dst,n,src,_,_) => probe(dst as usize,n as usize,src as usize) as u64);
unsafe extern "C" fn probe_write_user(dst: usize, src: usize, n: isize, _: u64, _: u64) -> i64 {
    let t = tls();
    return_if!(!(*t).sample.is_null() || !(*t).iter.is_null(), -sys::EPERM);
    (*t).window.len = 0;
    (*t).window.generation = 0;
    return_if!(n == 0, 0);
    let invalid = |p| p == 0 || synthetic(p);
    return_if!(n < 0 || invalid(dst) || invalid(src), -EFAULT);
    if matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0")) {
        copy(src as *const u8, dst as *mut u8, n as usize);
        return 0;
    }
    probe_copy(0, dst, src, n as usize, true)
}
unsafe fn probe_read_str(dst: Data, n: usize, src: Key) -> i64 {
    return_if!(dst.is_null() || src.is_null(), -EINVAL);
    algorithms::read_str(n, |i| *src.add(i), |i, b| dst.add(i).write(b))
}
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    return_if!(n == 0, 0);
    if synthetic(src as usize) {
        return probe_string(dst, n, src as usize, false, check_destination());
    }
    if !(*tls()).iter.is_null() {
        return probe_string(dst, n, src as usize, true, true);
    }
    let sample = sample();
    if !checked_read() && sample.is_none_or(|s| s.pid <= 0) {
        return probe_read_str(dst as Data, n, src as Key);
    }
    let exact = sample.is_none() && !sys::helpers::active();
    probe_string(dst, n, src as usize, exact, checked_read())
}
vm_helper!(tail_call(ctx, array, index, _, _) =>
    sys::tail::run(ctx, algorithms::map_fd(array), index as i32) as u64);
vm_helper!(get_func_ip(_, _, _, _, _) => callback(true).unwrap_or(0));
vm_helper!(get_attach_cookie(_, _, _, _, _) => callback(false).unwrap_or(0));
vm_helper!(set_retval(v, _, _, _, _) => override_value(0, v));
pub unsafe extern "C" fn get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let h = some_or_return!(stack_map(algorithms::map_fd(map)), -EINVAL);
    let skip = (flags as usize & 255).min(n as usize);
    let frames = some_or_return!(frames.get(skip..n as usize), -EINVAL);
    stack_trace::fill(&h, frames, flags)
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
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let skip = flags as usize & 255;
    let len = size.min((n as usize).saturating_sub(skip) * 8);
    if len > 0 {
        copy_nonoverlapping(frames.as_ptr().add(skip).cast(), dst, len);
    }
    if len < size {
        dst.add(len).write_bytes(0, size - len);
    }
    return_if!(n > 0 && skip > n as usize, -EFAULT);
    len as i64
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
unsafe extern "C" fn xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let start = some_or_return!(helpers::head(data, end, lo, hi, delta), -EINVAL);
    if start < lo {
        copy(data as *const u8, lo as *mut u8, (end - data) as usize);
    }
    p.cast::<u64>().write_unaligned(start.max(lo));
    0
}
unsafe extern "C" fn xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let next = some_or_return!(helpers::tail(data, end, lo, hi, delta), -EINVAL);
    if delta > 0 {
        core::ptr::write_bytes(end as *mut u8, 0, delta as usize);
    }
    p.cast::<u64>().add(1).write_unaligned(next);
    0
}

// Backends own 183/184/186. Shared IDs also require a matching address.
extern "C" fn signal_safe(id: u32, p: *const c_void) -> bool {
    match id {
        183 | 184 | 186 => true,
        173 => p == get_func_ip as _,
        174 => p == get_attach_cookie as _,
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
pub fn helper_entries(group: u32) -> &'static [HelperEntry] {
    macro_rules! entry {
        ($id:ident) => { entry!($id => $id) };
        ($id:ident => $f:path) => { entry!($id as $id => $f) };
        ($id:ident as $name:ident => $f:path) => {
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
    // The UAPI id normally determines both the public name and the implementation.
    macro_rules! entries {
        ($($(#[$attr:meta])* $id:ident $(as $alias:ident)? $(=> $f:path)?),* $(,)?) => {
            &[$($(#[$attr])* entry!($id $(as $alias)? $(=> $f)?)),*]
        }
    }
    const KERNEL: &[HelperEntry] = entries! {
        probe_read,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        get_numa_node_id => sys::helpers::node,
        get_smp_processor_id, csum_diff, xdp_adjust_head, xdp_adjust_tail,
        probe_read_kernel => probe_read, probe_read_user => probe_read,
        ktime_get_ns, ktime_get_boot_ns, ktime_get_tai_ns,
        #[cfg(target_os = "linux")]
        seq_printf,
        #[cfg(target_os = "linux")]
        copy_from_user_task,
        seq_write, snprintf, trace_printk, trace_vprintk,
        get_prandom_u32, get_current_pid_tgid,
        #[cfg(target_os = "linux")]
        get_current_cgroup_id => procfs::cgroup_id,
        get_ns_current_pid_tgid, get_current_uid_gid,
        get_current_task, get_current_task_btf => get_current_task, get_current_comm,
        override_return => override_value, strncmp, probe_write_user, set_retval,
        probe_read_user_str as probe_read_str => bpf_probe_read_str,
        probe_read_kernel_str => bpf_probe_read_str,
        probe_read_str as probe_str => bpf_probe_read_str,
        get_stack => bpftime_get_stack, get_stackid,
        ktime_get_coarse_ns, ringbuf_reserve, ringbuf_submit, ringbuf_discard,
        perf_event_output => bpf_perf_event_output, ringbuf_output, ringbuf_query,
        tail_call, get_attach_cookie, get_func_ip,
    };
    const MAPS: &[HelperEntry] = entries! {
        map_lookup_elem, map_update_elem, map_delete_elem, map_push_elem,
        map_pop_elem, map_peek_elem, map_lookup_percpu_elem,
    };
    const UFUNC: &[HelperEntry] = &[
        entry!(1001, __ebpf_call_find_ufunc_id),
        entry!(1000, __ebpf_call_ufunc_dispatcher),
    ];
    match group {
        1 => KERNEL,
        2 => MAPS,
        3 => UFUNC,
        _ => &[],
    }
}

/// Consumer callback for [`bpftime_poll_from_ringbuf`]; negative stops draining.
type RingbufFetchCb = extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

impl RingView {
    fn ring(&self) -> Option<Ring> {
        ringbuf::ring(self.data, self.tail, self.head, self.cap)
    }
    unsafe fn claims(&self) -> &ringbuf::Claims {
        &*self.head.add(1).cast()
    }
    // The second half is unused by padded records. Aligned tags are ready
    // ends and odd words identify the writer of a nonempty record.
    unsafe fn tag(&self, offset: usize) -> &AtomicU64 {
        sys::atom64(self.data.add(self.cap as usize + offset).cast())
    }
    unsafe fn advance(&self, ring: &Ring) {
        let head = sys::atom64(self.head);
        loop {
            // Order a ready tag before checking head, and each head update
            // before checking the next tag, so the two stores cannot both be missed.
            core::sync::atomic::fence(Ordering::SeqCst);
            let pos = head.load(Acquire);
            let claimed = self.claims().position();
            let mut end = pos;
            while end < claimed {
                let next = self.tag(ring.offset(end)).load(Acquire);
                if next <= end || next & 7 != 0 {
                    break;
                }
                end = next;
            }
            if end == pos || head.compare_exchange(pos, end, AcqRel, Acquire).is_err() {
                break;
            }
        }
    }
    pub(crate) unsafe fn claim(
        &self,
        size: usize,
    ) -> Result<(Ring, shm::ring::Reservation, &ringbuf::Claim), i64> {
        let ring = self.ring().ok_or(-EINVAL)?;
        #[cfg(target_os = "linux")]
        let owner = (helpers::identity::pid_namespace() << 32)
            | ((local_identity() as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        self.claims()
            .reserve(&ring, sys::atom64(self.tail), size, owner)
            .map(|(slot, claim)| (ring, slot, claim))
    }
    unsafe fn record(&self, off: usize) -> u32 {
        let header = self.data.add(off).cast();
        let len = load32(header);
        #[cfg(target_os = "linux")]
        if len & BUSY != 0
            && len != BUSY
            && off + 2 * HEADER <= self.cap as usize
            && ringbuf::abandoned(self.tag(off + HEADER).load(Acquire))
        {
            // A final submit may have raced the owner check.
            let last = load32(header);
            return if last == len {
                (len & !BUSY) | DISCARD
            } else {
                last
            };
        }
        len
    }
    // A dying writer may have published via either the head or a ready
    // tag. Recheck both before skipping its claim.
    unsafe fn gap(&self, ring: &Ring, pos: u64) -> Option<(u64, Option<&ringbuf::Claim>)> {
        return_if!(self.claims().position() <= pos, None);
        let tag = self.tag(ring.offset(pos));
        let ready = || {
            let end = tag.load(Acquire);
            end > pos && end & 7 == 0
        };
        return_if!(ready(), Some((pos, None)));
        let (end, claim) = self.claims().gap(pos)?;
        (!ready() && load64(self.head) == pos).then_some((end, Some(claim)))
    }
}
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<*mut u8, i64> {
    let r = ring_view(fd);
    let size = size as usize;
    let (ring, slot, claim) = r.claim(size)?;
    let data = r.data;
    let publish = |off: usize, len| {
        let header = data.add(off).cast::<u32>();
        header.add(1).write(fd as u32);
        store32(header, len);
    };
    let offset = if slot.padding == 0 { slot.offset } else { 0 };
    #[cfg(target_os = "linux")]
    if size != 0 {
        r.tag(offset + HEADER)
            .store(claim.owner.load(Acquire), Release);
    }
    if slot.padding != 0 {
        publish(slot.offset, (slot.padding - HEADER) as u32 | DISCARD);
    }
    publish(offset, size as u32 | BUSY);
    let head = sys::atom64(r.head);
    let start = claim.start.load(Ordering::Relaxed);
    // No other writer can advance past our start until we leave a ready
    // tag. Publish directly when there is no gap.
    if head.load(Acquire) == start {
        head.store(slot.end, Release);
    } else {
        r.tag(slot.offset).store(slot.end, Release);
    }
    claim.release();
    r.advance(&ring);
    Ok(data.add(offset + HEADER))
}
pub unsafe fn bpftime_ringbuf_submit(fd: i32, sample: *mut u8, discard: i32) {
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
    store32(header, len | if discard != 0 { DISCARD } else { 0 });
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
#[no_mangle]
pub unsafe extern "C" fn bpftime_poll_from_ringbuf(
    fd: i32,
    ctx: Ptr,
    cb: Option<RingbufFetchCb>,
) -> i32 {
    let r = ring_view(fd);
    let (ring, callback) = some_or_return!(r.ring().zip(cb), INVALID);
    let mut cons = load64(r.tail);
    let mut count = 0i32;
    while cons.is_multiple_of(8) {
        let off = ring.offset(cons);
        if cons >= load64(r.head) {
            let Some((next, claim)) = r.gap(&ring, cons) else {
                break;
            };
            if let Some(claim) = claim {
                cons = next;
                store64(r.head, cons);
                claim.release();
                store64(r.tail, cons);
            }
            r.advance(&ring);
            continue;
        }
        let len = r.record(off);
        if len & BUSY != 0 {
            break;
        }
        let size = (len & !DISCARD) as usize;
        let n = ringbuf::record_size(size)
            .ok()
            .filter(|&n| n <= r.cap as usize - off);
        let Some(next) = n.and_then(|n| cons.checked_add(n as u64)) else {
            break;
        };
        cons = next;
        let rc = if len & DISCARD == 0 {
            count = count.saturating_add(1);
            callback(ctx, r.data.add(off + HEADER) as *mut c_void, size)
        } else {
            0
        };
        store64(r.tail, cons);
        return_if!(rc < 0, rc);
    }
    count
}
#[cold]
fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}
#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    let rc = bpftime_map_apply(algorithms::map_fd(map), op, k as _, v as _, flags, false);
    algorithms::map_result(rc, host_errno)
}
vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) =>
    bpftime_map_lookup_elem_with_origin(algorithms::map_fd(m), k as *const u8, false) as u64);
vm_helper!(pub(crate) map_lookup_percpu_elem(m, k, c, _, _) =>
    map_lookup_percpu(algorithms::map_fd(m), k as *const u8, u32::try_from(c).unwrap_or(u32::MAX)) as u64);
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => map_op(1, m, k, v, f));
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => map_op(2, m, k, 0, 0));
vm_helper!(map_push_elem(m, v, f, _, _) => map_op(5, m, v, v, f));
vm_helper!(map_pop_elem(m, v, _, _, _) => map_op(7, m, v, v, 0));
vm_helper!(map_peek_elem(m, v, _, _, _) => map_op(6, m, v, v, 0));

// The BPF helper exposes only success or -1, even for detailed runtime errors.
fn perf_output_result(rc: i32) -> u64 {
    u64::from(rc < 0).wrapping_neg()
}

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
pub unsafe extern "C" fn bpf_perf_event_output(_: u64, m: u64, _: u64, d: u64, sz: u64) -> u64 {
    let fd = algorithms::map_fd(m);
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let ty = map_type(fd);
    let (data, size) = (d as *const u8, sz as usize);
    #[cfg(target_os = "linux")]
    if ty == 1004 {
        return perf_output_result(bpftime_shared_perf_event_output(fd, data, size));
    }
    return_if!(ty != 4, u64::MAX);
    let cpu = bpftime_get_perf_output_cpu();
    let slot = bpftime_map_lookup_elem_with_origin(fd, (&raw const cpu).cast(), false)
        .cast::<core::sync::atomic::AtomicI32>();
    return_if!(slot.is_null() || !slot.is_aligned(), u64::MAX);
    let event = (*slot).load(core::sync::atomic::Ordering::Acquire);
    perf_output_result(bpftime_perf_event_output(event, data, size))
}
unsafe extern "C" fn ringbuf_output(rb: u64, data: u64, size: u64, flags: u64, _: u64) -> u64 {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let buf = ring_reserve(algorithms::map_fd(rb), size).unwrap_or(null_mut());
    return_if!(buf.is_null(), u64::MAX);
    if size != 0 {
        core::ptr::copy(data as *const u8, buf, size as usize);
    }
    publish_record(buf.sub(HEADER).cast(), 0);
    0
}
vm_helper!(ringbuf_reserve(rb, size, _, _, _) =>
    ring_reserve(algorithms::map_fd(rb), size).unwrap_or(null_mut()) as u64);
// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    return_if!(data < 8 || !data.is_multiple_of(8), INVALID as u64);
    return_if!(!segment::bounds(data - 8, 8), INVALID as u64);
    bpftime_ringbuf_submit(*((data - 4) as *const i32), data as *mut u8, discard);
    0
}
vm_helper!(ringbuf_submit(data, _, _, _, _) => commit(data, 0));
vm_helper!(ringbuf_discard(data, _, _, _, _) => commit(data, 1));
unsafe extern "C" fn ringbuf_query(rb: u64, flags: u64, _: u64, _: u64, _: u64) -> u64 {
    let r = ring_view(algorithms::map_fd(rb));
    return_if!(r.data.is_null(), 0);
    shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags)
}

// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: *const u8, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    let len = instruction_bytes(p, n).map_or(0, |_| n);
    (0..len).map(move |i| p.cast::<Insn>().add(i).read_unaligned())
}
pub fn audit_async(words: &[u64]) -> u8 {
    let code = unsafe { instructions(words.as_ptr().cast(), words.len()) };
    audit::inspect(code, &[], false).1
}
record!(ProgState {
    owner: *const u8, next: *const u8, name: Name, data: *mut u8, count: usize, vm: *mut c_void, native: Native,
    loaded: bool, signal_ready: bool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64, helpers: [u8; 1024],
});
type Program = *mut ProgState;
type Name = *const c_char;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
use bpftime_vm::*;

// The nonmoving owner retains the name and private instruction copy until destruction.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prog_init(p: Program, backend: Name) {
    let p = &mut *p;
    let name = CStr::from_ptr(p.name).to_bytes();
    p.cuda &= name.starts_with(b"cuda__");
    p.rocm &= name.ends_with(b"__rocm");
    p.fd = -1;
    p.ticket = 0;
    if p.count != 0 {
        let code = core::slice::from_raw_parts_mut(p.data.cast(), p.count);
        audit::neutralize(code);
    }
    p.vm = ebpf_create(backend).cast();
    ebpf_register_data_bounds_check(p.vm.cast(), Some(in_segment), null_mut());
    let vm = p.vm.cast::<Vm>().as_mut();
    ebpf_set_lddw_helpers(vm, Some(map_ptr_by_fd), None, Some(map_val), None, None);
}
use register_helper as bpftime_rs_register;
pub unsafe fn register_helper(p: Program, id: u32, name: Name, func: Ptr) -> i32 {
    let p = &mut *p;
    let slot = some_or_return!(p.helpers.get_mut(id as usize), INVALID);
    let label = if name.is_null() { c"".as_ptr() } else { name };
    let rc = ebpf_register(p.vm.cast(), id, label, func);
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
    log_named(ring, 4, fmt, name_bytes(p.name), rc as u64);
}
fn log_named(ring: &LogRing, level: i32, fmt: &CStr, name: &[u8], value: u64) {
    let mut buf = [0; logger::MAX];
    let mut n = 0;
    let result = helpers::render(
        fmt.to_bytes_with_nul().iter().copied(),
        [0, value].into_iter(),
        false,
        |_, scratch| {
            for (dst, src) in scratch.iter_mut().zip(name) {
                *dst = *src;
            }
            name.len().min(scratch.len())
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

pub unsafe fn bpftime_init_standalone(p: Program) -> Name {
    let vm = (*bpftime_config()).vm_name.as_ptr();
    bpftime_rs_prog_init(p, vm);
    register_group(p, 1);
    register_group(p, 2);
    vm
}
unsafe fn register_group(p: Program, id: u32) {
    for h in helper_entries(id) {
        register_helper(p, h.id, h.name, h.func as Ptr);
    }
}

pub unsafe fn bpftime_rs_prog_aot(p: Program, data: *const u8, len: usize) -> i32 {
    (*p).reset(true);
    (*p).native = None;
    (*p).loaded = false;
    let Some(f) = ebpf_load_aot_object((*p).vm.cast(), data, len) else {
        program_error(&*p, c"Program %s AOT load failed", -1, false);
        return -1;
    };
    (*p).native = Some(f);
    (*p).loaded = true;
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_prog_unload(p: Program, destroy: bool) -> i32 {
    (*p).signal_ready = false;
    (*p).loaded = false;
    if destroy || (*p).aot || (*p).native.is_none() {
        (*p).native = None;
        ebpf_unload_code((*p).vm.cast());
    }
    if destroy {
        ebpf_destroy((*p).vm.cast());
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_load(p: Program, signal: bool, mut backend: Name) -> i32 {
    let device = (*p).cuda || (*p).rocm;
    let vm = (*p).vm.cast::<Vm>();
    // Additional links must not write state visible to armed traps.
    match signal {
        true if (*p).signal_ready => return 0,
        true if !(*p).loaded => return INVALID,
        // The VM still reports uBPF when the signal handler runs an AOT image.
        true if (*p).aot && (*p).native.is_some() => backend = core::ptr::null(),
        true => backend = ebpf_get_vm_name(vm.as_ref()),
        false => {
            (*p).reset(false);
            (*p).loaded = false;
            // Device backends consume the original instructions and resolve their own helpers.
            if !device {
                let len = ((*p).count * size_of::<Insn>()) as u32;
                let rc = ebpf_load(vm, (*p).data, len, null_mut());
                if rc < 0 {
                    program_error(&*p, c"Program %s load failed (%d)", rc, false);
                    return rc;
                }
            }
        }
    }
    let mut words = instructions((*p).data, (*p).count);
    let jit = (!backend.is_null()).then(|| CStr::from_ptr(backend).to_bytes());
    // A signal link requires both the bytecode audit and the actual
    // relocated helper implementations to pass before it can be armed.
    let external =
        device || ((*p).aot && (!signal || !ebpf_aot_signal_safe(vm.as_ref(), signal_safe)));
    let (pc, bits) = audit::validate(words.clone(), &(*p).helpers, signal, jit, external);
    let rejected = words.nth(pc as usize);
    if !signal {
        (*p).async_bits = bits;
        (*p).loaded = rejected.is_none();
    }
    if rejected.is_some() {
        let name = name_bytes((*p).name);
        log_emit(4, name);
        return -(if signal { sys::ENOTSUP } else { EINVAL }) as i32;
    }
    if !signal || (*p).native.is_none() {
        (*p).native = match jit {
            Some(_) if pc >= 0 => ebpf_compile(vm, null_mut()),
            _ => None,
        };
    }
    return_if!(!signal, 0);
    (*p).signal_ready = pc >= 0 && (*p).native.is_some();
    return_if!((*p).signal_ready, 0);
    let rc = -sys::ENOTSUP as i32;
    program_error(&*p, c"Program %s JIT failed, trap rejected", rc, false);
    rc
}
pub(crate) unsafe fn async_flags(p: *const ProgState) -> u8 {
    return_if!(sample().is_some() || !(*tls()).iter.is_null(), 0);
    let gen = async_generation();
    return_if!(gen == 0, 0);
    (*p).flags(gen, || chain_flags(&*p))
}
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
    let Some(prog) = p.as_ref() else {
        return INVALID;
    };
    let Some(out) = out.as_mut() else {
        return if signal {
            -sys::ENOTSUP as i32
        } else {
            INVALID
        };
    };
    if signal {
        if let (true, Some(f)) = (prog.signal_ready, prog.native) {
            *out = f(ctx, len);
            return 0;
        }
        return -sys::ENOTSUP as i32;
    }
    return_if!(prog.cuda || prog.rocm, INVALID);
    let flags = async_flags(p);
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { current_link() } else { link };
    let rc = crate::prog::execute(
        (ctx as u64, len, link),
        flags,
        || sys::tail::offload(p, ctx, len, None, flags),
        |val| match prog.native {
            Some(f) => {
                *val = f(ctx, len);
                0
            }
            None => ebpf_exec(prog.vm.cast(), ctx, len, val),
        },
        |val| *out = val,
    );
    if rc != 0 && prog.exec_error_logged.load(Ordering::Relaxed) == 0 {
        program_error(prog, c"Program %s ebpf_exec failed (%d)", rc, true);
    }
    rc
}
unsafe fn perf_set_enabled(enabled: *mut bool, value: bool) -> i32 {
    let flag = some_or_return!(enabled.cast::<AtomicBool>().as_ref(), INVALID);
    flag.store(value, Release);
    0
}
record!(PerfMapping {
    offset: usize,
    len: usize
});

// The producer owns the write lock while appending either record type.
struct PerfRing {
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    capacity: usize,
}
impl PerfRing {
    unsafe fn append<T>(&self, make: impl FnOnce(u16) -> T, buf: *const u8, size: usize) -> i32 {
        let (base, head, tail) = (self.base, self.head, self.tail);
        let ring = some_or_return!(Ring::new(base, tail, head, self.capacity), INVALID);
        return_if!(size > 0 && buf.is_null(), INVALID);
        let len = some_or_return!(shm::perf::record_size::<T>(size), -sys::E2BIG as i32);
        let pos = load64(head);
        let slot = status!(ring.reserve(pos, load64(tail), len.into(), Wrap::Split));
        let header = make(len);
        let bytes = (&raw const header).cast();
        ring.write(base, pos, bytes, size_of::<T>());
        if size > 0 {
            ring.write(base, pos + size_of::<T>() as u64, buf, size);
        }
        store64(head, slot.end);
        0
    }
    unsafe fn output(&self, lost: &AtomicU64, buf: *const u8, n: usize) -> i32 {
        perf::flush_lost(lost, |v| {
            self.append(|len| perf::lost(len, v), core::ptr::null(), 0)
        });
        perf::sample_result(lost, self.append(perf::sample, buf, n))
    }
}
// The caller supplies capacity initialized, lock-free atomic int32 slots.
pub fn update_pid(slots: &[core::sync::atomic::AtomicI32], pid: i32, insert: bool) -> bool {
    return_if!(pid <= 0, false);
    return_if!(insert, pid_set::add(slots, pid));
    pid_set::remove(slots, pid)
}
pub use platform::{bpftime_possible_cpus, bpftime_vcpu_slot_count, my_sched_getcpu};
pub fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = platform::tls();
    let b = t.cpu.get();
    return_if!((0..n).contains(&b), b);
    let cpu = platform::current_cpu(t);
    return_if!((0..n).contains(&cpu), cpu);
    b.max(0) % n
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
pub use platform::tls as execution_tls;
pub fn override_vcpu(vcpu: i32) -> (i32, bool) {
    let t = platform::tls();
    let old = (t.cpu.get(), t.leased.get());
    if vcpu >= 0 {
        t.cpu.set(vcpu);
        t.leased.set(false);
    }
    old
}
pub fn restore_vcpu((cpu, leased): (i32, bool)) {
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

    #[test]
    fn stub_reads_are_bounded_and_leave_errno_unchanged() {
        unsafe {
            let off = sys::task::tp_offset() as u32;
            let err = sys::errno();
            let before = err.read();
            let mut buf = [0xab_u8; 129];
            let dst = buf.as_mut_ptr() as usize;
            let read = |n: isize, addr| probe(dst, n as usize, addr);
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
            assert_eq!(probe_write_user(FSBASE, dst, 1, 0, 0), -EFAULT);
            assert_eq!(read(-1, FSBASE), -EFAULT);
            assert_eq!(read(8, usize::MAX - 2), -EFAULT);
            assert_eq!(probe(0, 1, FSBASE), -EFAULT);
            if checked_read() {
                assert_eq!(probe(0x10000, 1, FSBASE), -EFAULT);
                assert_eq!(
                    bpf_probe_read_str(0x10000, 1, TLS_SET as u64, 0, 0),
                    -EFAULT
                );
                assert_eq!(read(1, 1), -EFAULT);
            }
            assert_eq!(err.read(), before);
        }
    }
}

// By-value ebpf_ufunc_func_info with integer type tags.
#[repr(C)]
pub struct Ufunc {
    pub name: [u8; 64],
    pub func: Ptr,
    pub ret: u32,
    pub args: [u32; 6],
    pub count: i32,
    pub id: i32,
    pub attached: bool,
}
pub(crate) type Ptr = *mut c_void;
type Callback = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;

pub use ufunc::{register as register_ufunc, resolve as resolve_ufunc};
unsafe extern "C" fn __ebpf_call_find_ufunc_id(name: Name) -> i64 {
    return_if!(name.is_null(), -1);
    ufunc::find(|i| *name.add(i) as u8)
}
unsafe extern "C" fn __ebpf_call_ufunc_dispatcher(id: u64, args: u64) -> u64 {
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
record!(
    LogRecord {
        level: i32,
        len: u32,
        data: [u8; 1008]
    },
    Clone,
    Copy
);
static LOG_RING: AtomicPtr<LogRing> = AtomicPtr::new(null_mut());
// Pair unbind and the reader check with drain entry in a single total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(crate) unsafe fn bind_log_ring(ring: *mut LogRing) -> bool {
    LOG_RING.store(ring, Ordering::SeqCst);
    DRAINS.load(Ordering::SeqCst) == 0
}
pub fn log_level(console: bool) -> i32 {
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
pub unsafe fn log_emit(level: i32, data: &[u8]) {
    if let Some(ring) = LOG_RING.load(Ordering::Acquire).as_ref() {
        ring.push(level, data);
    }
}
pub unsafe fn drain_logs(out: &mut [LogRecord]) -> usize {
    return_if!(out.is_empty(), 0);
    DRAINS.fetch_add(1, Ordering::SeqCst);
    let n = LOG_RING.load(Ordering::SeqCst).as_ref().map_or(0, |ring| {
        let records =
            core::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len().min(ring.slots()));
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
export!(fn bpftime_global_shm_is_initialized() -> bool => session::INITIALIZED.load(Acquire));
export!(unsafe fn bpftime_initialize_global_shm(mode:i32) => { let _ = initialize_global_shm(mode); });
export!(unsafe fn bpftime_destroy_global_shm() => { detach_global_shm(); });
unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(null_mut()), false);
    if session::INITIALIZED.swap(false, AcqRel) {
        storage::gpu_before_unmap();
        segment::close_session();
    }
    true
}
export!(unsafe fn bpftime_remove_global_shm() => { bpftime_rs_shm_remove(shm_name()); });
pub(crate) unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    CStr::from_ptr(p).to_bytes()
}
#[cfg(target_os = "linux")]
pub use sys::shm::{lock as lifecycle_lock, unlock as lifecycle_unlock};
type Reserve = fn(i32) -> i32;
type ReleaseFd = fn(i32);

// Only the payload of the selected handler is valid during installation.
enum Init {
    Map(Name, MapAttr),
    Alias(i32),
    Link(i32, i32, i32, Option<u64>),
    Program(Name, i32, *const u8, usize, *const u8, usize),
    Event(Name, i32, i32, u64, usize, bool, i32),
}
impl Init {
    unsafe fn install(self, fd: i32) -> i32 {
        return_if!(segment::header().is_none(), MISSING);
        let slot = if fd < 0 { bpftime_reserve_fd() } else { fd };
        return_if!(slot < 0, slot);
        let rc = install(slot, &self, fd >= 0);
        if rc < 0 && fd < 0 {
            bpftime_release_fd(slot);
        }
        rc
    }
}
export!(unsafe fn bpftime_progs_create(fd: i32, code: *const u8, n: usize, name: Name, ty: i32) -> i32 =>
    bpftime_publish_prog(fd, code, n, name, ty, core::ptr::null(), 0));
pub unsafe extern "C" fn bpftime_publish_prog(
    fd: i32,
    code: *const u8,
    n: usize,
    name: Name,
    ty: i32,
    object: *const u8,
    object_len: usize,
) -> i32 {
    return_if!(n == 0 || instruction_bytes(code, n).is_none(), INVALID);
    return_if!(name_bytes(name).len() >= 40, -sys::ENAMETOOLONG);
    Init::Program(name, ty, code, n, object, object_len).install(fd)
}
pub unsafe fn maps_dup(old: i32, new: i32) -> i32 {
    return_if!(old == new && new >= 0, INVALID);
    return_if!(!is_map(old), -sys::EBADF);
    Init::Alias(old).install(new)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 {
    return_if!(args.is_null(), INVALID);
    let [prog, target, ty] = args.cast::<[u32; 3]>().read_unaligned();
    // Non-perf targets can be ifindices. Only BPF_PERF_EVENT has a cookie.
    return_if!(get(prog as i32, 3).is_none(), -sys::EBADF);
    let cookie = if ty == 41 {
        return_if!(get(target as i32, 4).is_none(), -sys::EBADF);
        Some(args.cast::<u64>().add(2).read_unaligned())
    } else {
        None
    };
    Init::Link(prog as i32, target as i32, 0, cookie).install(fd)
}
pub unsafe fn attach_link(fd: i32, perf: i32, prog: i32, cookie: Option<u64>, owner: i32) -> i32 {
    return_if!(!is_program(prog) || !is_perf_event(perf), MISSING);
    Init::Link(prog, perf, owner, cookie).install(fd)
}
export!(unsafe fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 => attach_link(-1, perf, prog, None, 0));
unsafe fn event(fd: i32, ty: i32, name: Name, probe: Option<(i32, u64, usize)>) -> i32 {
    let custom = probe.is_none();
    let (id, value, aux) = probe.unwrap_or_default();
    // Only module probes use signed file offsets. Zero denotes the module base.
    let module = !custom && ty >= 6 && !matches!(ty, 8 | 9);
    return_if!(module && i64::try_from(value).is_err(), INVALID);
    let mut slot = -1;
    if name_bytes(name).len() >= 72 {
        slot = spill(name, -1);
        return_if!(slot < 0, slot);
    }
    let rc = Init::Event(name, ty, id, value, aux, custom, slot).install(fd);
    shm::perf::finish(slot, rc, |idx| {
        spill(null_mut(), idx);
    })
}
pub unsafe fn probe_event(fd: i32, pid: i32, name: Name, value: u64, ty: i32, aux: usize) -> i32 {
    let rc = event(fd, ty, name, Some((pid, value, aux)));
    return_if!(rc < 0 || !matches!(ty, 6 | 7), rc);
    if let Some(ring) = LOG_RING.load(Acquire).as_ref() {
        let fmt = c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx";
        log_named(ring, 2, fmt, name_bytes(name), value);
    }
    rc
}
export!(unsafe fn bpftime_uprobe_create(fd: i32, pid: i32, name: Name, value: u64,
    ret: bool, aux: usize) -> i32 =>
    probe_event(fd, pid, name, value, 6 + ret as i32, aux));
export!(unsafe fn bpftime_add_custom_perf_event(ty: i32, name: Name) -> i32 => event(-1, ty, name, None));
pub unsafe fn bpftime_rocm_attach_create(fd: i32, name: Name, ret: bool) -> i32 {
    let mut buf = [0u8; 2048];
    let prefix: &[u8] = if ret { b"rocm:exit:" } else { b"rocm:entry:" };
    let name = name_bytes(name);
    return_if!(name.len() >= buf.len() - prefix.len(), -sys::ENAMETOOLONG);
    for (out, &b) in buf.iter_mut().zip(prefix.iter().chain(name)) {
        *out = b;
    }
    event(fd, 1018, buf.as_ptr().cast(), None)
}
pub fn is_map(fd: i32) -> bool {
    !bpftime_handler(fd, 1).is_null()
}
pub fn is_program(fd: i32) -> bool {
    !bpftime_handler(fd, 3).is_null()
}
pub fn is_perf_event(fd: i32) -> bool {
    !bpftime_handler(fd, 4).is_null()
}
pub fn map_type(fd: i32) -> i32 {
    unsafe { get(fd, 1).map_or(-1, |h| h.ty) }
}
pub use dispatch::{
    is_gpu as map_is_gpu, ARRAY as ARRAY_MAP, GPU_KERNEL_SHARED_ARRAY_MAP, PROG_ARRAY, RINGBUF,
};
export!(unsafe fn bpftime_map_lookup_elem(fd: i32, k: *const u8) -> *const u8 => bpftime_map_lookup_elem_with_origin(fd, k, true));
export!(unsafe fn bpftime_map_update_elem(fd: i32, k: *const u8, v: *const u8, flags: u64) -> i64 =>
    bpftime_map_update_elem_with_origin(fd, k, v, flags, true));
extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    unsafe { get(fd as i32, 1).map_or(u64::MAX, |_| fd as u64) }
}
extern "C" fn map_val(map: u64) -> u64 {
    unsafe {
        // Keep the large relocation scratch off the common stack frame.
        #[inline(never)]
        unsafe fn first<const N: usize>(fd: i32) -> u64 {
            let mut key = [0u64; N];
            let p = key.as_mut_ptr().cast();
            let rc = bpftime_map_apply(fd, 4, core::ptr::null(), p, 0, true);
            return_if!(rc < 0, 0);
            bpftime_map_lookup_elem_with_origin(fd, p, false) as u64
        }
        match get(map as i32, 1).map_or(0, |h| h.attr.key_size) {
            0..=512 => first::<64>(map as i32),
            513..=4096 => first::<512>(map as i32),
            _ => 0,
        }
    }
}
#[repr(C)]
pub struct RingView {
    data: *mut u8,
    pub tail: *mut u64,
    pub head: *mut u64,
    cap: u32,
}
pub unsafe fn set_event_enabled(fd: i32, value: bool) -> i32 {
    let h = some_or_return!(get(fd, 4), MISSING);
    perf_set_enabled((&raw const h.enabled).cast_mut(), value)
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
pub unsafe fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    live_fds()
        .any(|i| {
            program(i, -1)
                .is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
        })
        .into()
}
pub fn bpftime_shm_lock_try_acquire(m: &ShmLock) -> bool {
    m.take().map(core::mem::forget).is_some()
}
pub fn bpftime_shm_lock_trylock_skips() -> u64 {
    lock::SHM_TRYLOCK_SKIPS.load(core::sync::atomic::Ordering::Relaxed)
}
record!(AsyncRule {
    is_index: bool,
    prog_index: i32,
    nth: u8,
    pattern: [c_char; 32]
});
pub use session::rules as async_rules;
pub use sys::tail::drop_targets;
record!(AsyncFrame {
    ready: core::sync::atomic::AtomicU8,
    executing: core::sync::atomic::AtomicU8,
    tail_call_depth: u8,
    has_cookie: u8,
    target_prog_fd: i32,
    target_ticket: u64,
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
    owner::after_fork();
    tls().write_bytes(0, 1);
    sys::task::after_fork();
    if let Some(k) = kernel() {
        (k.after_fork)();
    }
    COMM.store(null_mut(), Release);
    #[cfg(target_os = "linux")]
    helpers::identity::reset()
}
static KERNEL: AtomicPtr<KernelHooks> = AtomicPtr::new(null_mut());
static ATTACH: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[no_mangle]
pub extern "C" fn bpftime_set_hooks(kind: i32, hooks: Ptr) {
    if kind == 3 {
        ATTACH.store(hooks, Release)
    }
}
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
unsafe fn kernel() -> Option<&'static KernelHooks> {
    KERNEL.load(Acquire).as_ref()
}
pub unsafe fn bpftime_shared_perf_event_output(fd: i32, data: *const u8, len: usize) -> i32 {
    return_if!(map_type(fd) != 1004, INVALID);
    kernel().map_or(-sys::ENOTSUP as i32, |k| {
        (k.output)(bpftime_map_storage(fd).cast(), data, len) as i32
    })
}
pub(crate) unsafe fn kernel_run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    kernel().map_or(-sys::ENOTSUP, |k| (k.run)(fd, ctx, len, out))
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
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
    #[cfg(target_os = "linux")]
    sys::helpers::init_vdso();
    defaults();
    FORK_STATUS = pthread_atfork(0, 0, after_fork);
}
pub use segment::created as bpftime_created;
pub use sys::helpers::tls as helper_tls;
pub fn bpftime_capacity() -> usize {
    unsafe { segment::table().len() }
}
pub fn in_shm(p: *const c_void) -> bool {
    p.cast::<u8>() != segment::base() && segment::bounds(p as u64, 1)
}
pub use segment::state_mapping;
pub fn bpftime_ready(fd: i32) -> bool {
    unsafe {
        let sw = bpftime_perf_data(fd);
        if !sw.is_null() {
            return_if!(!perf_ready(sw), false);
            let b = segment::base().wrapping_add((*sw).mapping.offset);
            return load64(b.add(1024).cast()) != load64(b.add(1032).cast());
        }
        let r = ring_view(fd);
        let ring = some_or_return!(r.ring(), false);
        let cons = load64(r.tail);
        return_if!(!cons.is_multiple_of(8), false);
        if cons < load64(r.head) {
            r.record(ring.offset(cons)) & BUSY == 0
        } else {
            r.gap(&ring, cons).is_some()
        }
    }
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
pub(crate) mod tests;
