// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! VM register adapters. Pointers encoded in registers require verified spans.
use super::{
    helpers::{self, algorithms},
    ufunc,
};
use crate::{
    logger,
    map::{ringbuf::HEADER, stack_trace, Data, Key},
    shm::{self, segment},
    sys::{self, platform, EINVAL},
    *,
};
use core::{
    ptr::{copy, copy_nonoverlapping},
    sync::atomic::{Ordering, Ordering::Acquire},
};
#[cfg(target_os = "linux")]
use sys::helpers::procfs;
use sys::task::{active as callback_active, ProbeWindow};
// Private VM adapters have five registers. Only the VM or a caller supplying
// verified register values may enter them, even when a pointer is encoded as u64.
macro_rules! vm_helper {
    ($vis:vis $name:ident($a:tt, $b:tt, $c:tt, $d:tt, $e:tt) => $body:expr) => {
        $vis unsafe extern "C" fn $name($a: u64, $b: u64, $c: u64, $d: u64, $e: u64) -> u64 {
            $body
        }
    };
}
vm_helper!(pub(crate) get_ns_current_pid_tgid(_dev, _ino, dst, size, _) => {
    // The verifier supplies a writable output buffer. An invalid size or
    // namespace clears it, including on platforms without PID namespaces.
    return_if!(dst == 0 || !valid_buffer(dst, size), -EINVAL as u64);
    #[cfg(target_os = "linux")]
    if size == 8 && helpers::identity::own_namespace(_dev, _ino) {
        let id = unsafe { local_identity() };
        unsafe { (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]) };
        return 0;
    }
    unsafe { core::ptr::write_bytes(dst as Data, 0, size as usize) };
    #[cfg(target_os="macos")]
    return_if!(size==8,-sys::EOPNOTSUPP as u64);
    INVALID as u64
});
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
vm_helper!(get_current_uid_gid(_, _, _, _, _) => PROCESS.uid_gid());
vm_helper!(get_smp_processor_id(_, _, _, _, _) => my_sched_getcpu().max(0) as u64);
#[cold]
unsafe fn prng_seed(state: &u64) -> u64 {
    // Mix clock, hardware counter, TLS and stack addresses.
    #[cfg(target_arch = "x86_64")]
    let hw = unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(target_arch = "aarch64")]
    let hw: u64;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("mrs {}, cntvct_el0", out(reg) hw)
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let hw = 0u64;
    algorithms::seed(hw ^ core::ptr::from_ref(state) as u64, &raw const hw as u64)
}

// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
unsafe extern "C" fn csum_diff(from: Key, from_size: i32, to: Key, to_size: i32, seed: i32) -> i64 {
    return_if!((from_size | to_size) & 3 != 0, -sys::EINVAL);
    let words = |p: Key, size: i32| {
        let n = if p.is_null() { 0 } else { size.max(0) / 2 } as usize;
        (0..n).map(move |i| unsafe { p.cast::<u16>().add(i).read_unaligned() })
    };
    algorithms::checksum(
        seed,
        words(from, from_size).map(|v| !v).chain(words(to, to_size)),
    )
}
pub(crate) unsafe extern "C" fn strncmp(a: Key, size: u64, b: Key) -> i64 {
    return_if!(a.is_null() || b.is_null(), -sys::EINVAL);
    algorithms::strncmp(size as usize, |i| {
        (unsafe { *a.add(i) }, unsafe { *b.add(i) })
    })
}
// One snapshot per outer event, shared by nested tail calls. The backing
// bytes live only for this call instead of reserving 512 bytes in every slot.
pub(crate) unsafe fn with_window<T>(run: impl FnOnce() -> T) -> T {
    let t = tls();
    return_if!(t.is_null(), run());
    let mut window: ProbeWindow = unsafe { core::mem::zeroed() };
    let saved = unsafe { (&raw mut (*t).window).replace(&raw mut window) };
    let result = run();
    unsafe { (*t).window = saved };
    result
}
#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(w: &mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let c = unsafe { &*config_ptr() };
    let bytes = c.probe_read_window_bytes.min(512);
    let pre = c.probe_read_lookbehind_bytes.min(bytes);
    let direct = || unsafe { probe_copy(0, dst, src, size, false) };
    return_if!(bytes == 0, direct());
    if let Some(hit) = w.hit(src, size) {
        unsafe { copy_nonoverlapping(hit.as_ptr(), dst as Data, size) };
        return 0;
    }
    w.refill(bytes as usize, pre as usize, src, size, |buf, behind| {
        // Land the requested bytes through the kernel so a bad destination
        // fails the fill. Complete the snapshot only after that succeeded.
        let base = buf.as_mut_ptr() as usize;
        let end = behind + size;
        let local = [[base, behind], [dst, size], [base + end, buf.len() - end]];
        let remote = [src - behind, buf.len()];
        let got = unsafe { transfer(local_pid(), &local, remote, false) };
        if got >= end {
            unsafe { copy_nonoverlapping(dst as Key, buf.as_mut_ptr().add(behind), size) };
        }
        got
    })
    .unwrap_or_else(direct)
}

unsafe fn probe_string(dst: usize, size: usize, src: usize, exact: bool, checked: bool) -> i64 {
    return_if!(
        dst < 4096 || !valid_buffer(dst as u64, size as u64) || synthetic(dst),
        -EFAULT
    );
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
                (unsafe { synthetic_read(to, buf.len(), addr, false) }) == 0
            } else if exact {
                (unsafe { probe_copy(0, to, addr, buf.len(), false) }) == 0
            } else {
                (unsafe { probe(to, buf.len(), addr) }) == 0
            }
        },
        |i, buf| {
            let src = buf.as_ptr() as usize;
            return_if!(
                checked,
                unsafe { probe_copy(0, dst + i, src, buf.len(), true) } == 0
            );
            // Unchecked builds still read remote samples through the kernel.
            unsafe { copy_nonoverlapping(buf.as_ptr(), (dst + i) as Data, buf.len()) };
            true
        },
    )
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    safe fn getprogname() -> Name;
}
// BPF supplies readable format/argument storage and a writable destination.
// Never borrow potentially shared, unaligned argument words as a Rust slice.
pub(super) unsafe fn format_output(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
    trace: bool,
) -> i64 {
    let mut buf = [0u8; 1024];
    let bound = size.min(buf.len() as u64);
    let limit = if trace { bound } else { isize::MAX as u64 };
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
            unsafe { *((fmt + i) as Key) }
        });
        let args = (0..len / 8)
            .map(|i| unsafe { (data as Key).cast::<u64>().add(i as usize).read_unaligned() });
        let string = |arg: u64, buf: &mut [u8]| {
            let p = buf.as_mut_ptr() as usize;
            let n = if trace {
                unsafe { probe_string(p, buf.len(), arg as usize, true, false) }
            } else {
                unsafe { bpf_probe_read_str(p, buf.len(), arg, 0, 0) }
            };
            alias |= n > 0 && overlaps(arg, n as u64);
            (n - 1).max(0) as usize
        };
        status!(helpers::render(bytes, args, trace, string, |b, n| {
            if used < available {
                unsafe { out.add(used).write_bytes(b, n.min(available - used)) };
            }
            used = used.saturating_add(n);
        }));
        if trace {
            return_if!(used > logger::MAX, -sys::ENOSPC);
            unsafe { log_emit(-1, buf.get(..used).unwrap_or_default()) };
            return used as i64;
        }
        let n = used.min(cap);
        let dst = dst as Data;
        if n > available {
            return_if!(alias || overlaps(fmt, end), -EINVAL);
            out = dst;
            available = cap;
            continue;
        }
        if n != 0 && out != dst {
            unsafe { copy_nonoverlapping(out, dst, n) };
        }
        if size != 0 {
            unsafe { dst.add(n).write(0) };
        }
        return used as i64 + 1;
    }
}
vm_helper!(pub trace_printk(fmt, size, a, b, c) =>
    unsafe { trace_vprintk(fmt, size, [a, b, c].as_ptr() as u64, 24) });
pub(crate) unsafe extern "C" fn trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    (unsafe { format_output(0, size, fmt, data, len, true) }) as u64
}
vm_helper!(pub(crate) snprintf(dst, size, fmt, data, len) =>
    (unsafe { format_output(dst, size, fmt, data, len, false) }) as u64);
#[cfg(target_os = "linux")]
use super::iter::{copy_from_user_task, seq_printf, seq_write};
use algorithms::EFAULT;
use helpers::valid_buffer;
use sys::helpers::probe_copy;
#[cfg(target_os = "linux")]
use sys::helpers::transfer;
#[cfg(not(target_os = "linux"))]
vm_helper!(seq_write(_, _, _, _, _) => -sys::EOPNOTSUPP as u64);

pub(crate) unsafe extern "C" fn get_prandom_u32() -> u64 {
    let t = tls();
    return_if!(t.is_null(), 0);
    let state = unsafe { &mut (*t).random };
    if *state == 0 {
        *state = unsafe { prng_seed(state) };
    }
    let value;
    (*state, value) = algorithms::prandom(*state);
    value as u64
}
vm_helper!(ktime_get_ns(_, _, _, _, _) => sample_clock(unsafe { sample() }, monotonic));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(ktime_get_coarse_ns(_, _, _, _, _) => sample_clock(unsafe { sample() }, || clock(6)));
pub(crate) unsafe fn sample() -> Option<&'static PerfSample> {
    unsafe { tls().as_ref()?.sample.as_ref() }
}
fn sample_clock(sample: Option<&PerfSample>, clock: impl FnOnce() -> u64) -> u64 {
    sample
        .map(|s| s.ktime_ns)
        .filter(|&ns| ns != 0)
        .unwrap_or_else(clock)
}
vm_helper!(ktime_get_tai_ns(_, _, _, _, _) => clock(if cfg!(target_os = "linux") { 11 } else { 0 }));
pub(crate) unsafe fn local_identity() -> u64 {
    let pid = (local_pid() as u64) << 32;
    let t = tls();
    return_if!(t.is_null(), pid | sys::helpers::tid() as u64);
    let caller = unsafe { (*t).caller };
    return_if!(caller != 0, pid | caller as u64);
    if unsafe { (*t).tid } == 0 || !PROCESS.fork_ready.load(Ordering::Relaxed) {
        unsafe { (*t).tid = sys::helpers::tid() };
    }
    pid | unsafe { (*t).tid } as u64
}
vm_helper!(pub(crate) get_current_pid_tgid(_,_,_,_,_) => unsafe { identity() });
pub unsafe fn identity() -> u64 {
    if let Some(s) = unsafe { sample() }.filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    let id = unsafe { local_identity() };
    #[cfg(target_os = "linux")]
    {
        let t = tls();
        return_if!(t.is_null() || unsafe { (*t).caller } != 0, id);
        if unsafe { (*t).host_tid } == 0 || !PROCESS.fork_ready.load(Ordering::Relaxed) {
            let root = unsafe { &raw const (*agent_config()).host_procfs };
            let id = helpers::identity::translate(unsafe { &*root.cast::<[u8; 1024]>() }, id);
            return_if!(!PROCESS.fork_ready.load(Ordering::Relaxed), id);
            unsafe { (*t).host_tid = id as u32 };
        }
        (u64::from(PROCESS.host_pid.load(Acquire)) << 32) | u64::from(unsafe { (*t).host_tid })
    }
    #[cfg(target_os = "macos")]
    id
}
pub use sys::task::current as current_task;
vm_helper!(get_current_task(_,_,_,_,_) => current_task());

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    return_if!(dst.is_null(), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    return_if!(size == 0, -EINVAL);
    let mut name = unsafe { sample() }.map_or(null_mut(), |s| s.comm.cast_mut());
    if name.is_null() {
        name = PROCESS.comm.load(Acquire);
    }
    #[cfg(target_os = "macos")]
    if name.is_null() {
        name = getprogname().cast_mut();
        PROCESS.comm.store(name, Release);
    }
    #[cfg(target_os = "linux")]
    let mut fallback = [0u8; 32];
    #[cfg(target_os = "linux")]
    {
        let path = PROCESS.path.get().cast::<c_char>();
        let cache = &PROCESS.comm;
        if name.is_null() {
            if let Err(p) = cache.compare_exchange(null_mut(), path, Acquire, Acquire) {
                name = p;
            } else {
                // The CAS reserves this fixed buffer until the release store.
                let nr = if sys::helpers::X86 { 267 } else { 78 }; // readlinkat
                let n = (unsafe { sys::helpers::at(nr, c"/proc/self/exe", path as usize, 4096) })
                    as usize;
                if n < 4096 {
                    unsafe { path.add(n).write(0) };
                    name = unsafe {
                        path.add(algorithms::basename(
                            (0..n).map(|i| *path.cast::<u8>().add(i)),
                        ))
                    };
                }
                cache.store(name, Release);
            }
        }
        if name == path {
            let n = procfs::proc_reader(c"/proc/self/comm")
                .map_or(0, |mut read| read(&mut fallback[..31]));
            if let Some(b @ b'\n') = fallback.get_mut(n.wrapping_sub(1)) {
                *b = 0;
            }
            name = fallback.as_mut_ptr().cast();
            if n == 0 {
                name = null_mut();
            }
        }
    }
    if name.is_null() {
        unsafe { dst.write_bytes(0, size) };
        return -sys::ENOENT;
    }
    let n = (0..size - 1)
        .take_while(|&i| unsafe { *name.add(i) } != 0)
        .count();
    unsafe { copy(name, dst, n) };
    unsafe { dst.add(n).write_bytes(0, size - n) };
    0
}
vm_helper!(pub(crate) get_current_comm(dst,n,_,_,_) => (unsafe { comm(dst as *mut c_char,n as usize) }) as u64);
// Outside a program or event, checked probes still have to validate an
// arbitrary native destination. In a callback the destination is a BPF
// stack/map buffer, as on a regular event-window hit.
fn check_destination() -> bool {
    checked_read() && platform::tls().is_none_or(|t| t.entry.get().0 == 0) && !callback_active()
}

fn synthetic(src: usize) -> bool {
    sys::task::SUPPORTED && src >= 0xffff_0000_0000_0000
}

#[inline(never)]
unsafe fn synthetic_read(dst: usize, n: usize, src: usize, checked: bool) -> i64 {
    return_if!(dst < 4096 || synthetic(dst), -EFAULT);
    let (offset, bytes) = some_or_return!(algorithms::tp_stub(src), -EFAULT);
    return_if!(n > algorithms::STUB_SIZE - offset, -EFAULT);
    let mut stub = [0u8; algorithms::STUB_SIZE];
    stub[..8].copy_from_slice(&bytes);
    unsafe { read_memory(dst, stub.as_ptr() as usize + offset, n, checked) }
}
unsafe fn read_memory(dst: usize, src: usize, n: usize, checked: bool) -> i64 {
    return_if!(checked, unsafe { probe_copy(0, dst, src, n, false) });
    unsafe { copy(src as Key, dst as Data, n) };
    0
}
fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}
pub unsafe fn probe(dst: usize, n: usize, src: usize) -> i64 {
    return_if!(n == 0, 0);
    let invalid = |addr: usize| !valid_buffer(addr as u64, n as u64);
    return_if!(invalid(dst) || invalid(src), -EFAULT);
    return_if!(synthetic(src), unsafe {
        synthetic_read(dst, n, src, check_destination())
    });
    let t = some_or_return!(unsafe { tls().as_ref() }, unsafe {
        read_memory(dst, src, n, checked_read())
    });
    return_if!(!t.iter.is_null(), unsafe {
        probe_copy(0, dst, src, n, false)
    });
    #[cfg(target_os = "linux")]
    {
        // A replay's task and stack remain local even for a remote PID.
        let task = core::ptr::from_ref(&t.task) as usize;
        let stack = crate::ZERO_STACK.as_ptr() as usize;
        if helpers::contains(task, size_of::<TaskStruct>(), src, n)
            || helpers::contains(stack, sys::task::SIZE, src, n)
        {
            return unsafe { read_memory(dst, src, n, check_destination()) };
        }
        if let Some(s) = unsafe { t.sample.as_ref() }.filter(|s| s.pid > 0) {
            if s.stack_data.is_null() || !helpers::contains(s.stack_rsp, s.stack_len, src, n) {
                return unsafe { probe_copy(s.pid, dst, src, n, false) };
            }
            let local = s.stack_data as usize + (src - s.stack_rsp);
            return unsafe { read_memory(dst, local, n, checked_read()) };
        }
        if checked_read() {
            if let Some(w) = unsafe { t.window.as_mut() } {
                return unsafe { probe_window(w, dst, src, n) };
            }
        }
    }
    unsafe { read_memory(dst, src, n, checked_read()) }
}
vm_helper!(probe_read(dst,n,src,_,_) => (unsafe { probe(dst as usize,n as usize,src as usize) }) as u64);
pub(crate) fn overlaps<T>(dst: usize, len: usize, table: &T) -> bool {
    let start = core::ptr::from_ref(table) as usize;
    dst < start.saturating_add(size_of::<T>()) && start < dst.saturating_add(len)
}
pub(crate) unsafe extern "C" fn probe_write_user(
    dst: usize,
    src: usize,
    n: isize,
    _: u64,
    _: u64,
) -> i64 {
    let t = some_or_return!(unsafe { tls().as_ref() }, -sys::EPERM);
    return_if!(!t.sample.is_null() || !t.iter.is_null(), -sys::EPERM);
    if let Some(w) = unsafe { t.window.as_mut() } {
        w.len = 0;
    }
    return_if!(n == 0, 0);
    let invalid = |p| !valid_buffer(p as u64, n as u64) || synthetic(p);
    return_if!(invalid(dst) || invalid(src), -EFAULT);
    let n = n as usize;
    return_if!(
        overlaps(dst, n, &sys::task::THREADS) || overlaps(dst, n, &PROCESS),
        -EFAULT
    );
    let checked = !matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0"));
    return_if!(checked, unsafe { probe_copy(0, dst, src, n, true) });
    unsafe { copy(src as Key, dst as Data, n) };
    0
}
pub(crate) unsafe fn probe_read_str(dst: Data, n: usize, src: Key) -> i64 {
    return_if!(dst.is_null() || src.is_null(), -EINVAL);
    algorithms::read_str(
        n,
        |i| unsafe { *src.add(i) },
        |i, b| unsafe { dst.add(i).write(b) },
    )
}
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    return_if!(n == 0, 0);
    let src = src as usize;
    return_if!(synthetic(src), unsafe {
        probe_string(dst, n, src, false, check_destination())
    });
    if unsafe { tls().as_ref() }.is_some_and(|t| !t.iter.is_null()) {
        return unsafe { probe_string(dst, n, src, true, true) };
    }
    let sample = unsafe { sample() };
    if !checked_read() && sample.is_none_or(|s| s.pid <= 0) {
        return unsafe { probe_read_str(dst as Data, n, src as Key) };
    }
    let exact = sample.is_none() && !callback_active();
    unsafe { probe_string(dst, n, src, exact, checked_read()) }
}
vm_helper!(tail_call(ctx, array, index, _, _) =>
    (unsafe { super::tail::run(ctx, algorithms::map_fd(array), index as i32) }) as u64);
vm_helper!(get_func_ip(_, _, _, _, _) => callback(true).unwrap_or(0));
vm_helper!(get_attach_cookie(_, _, _, _, _) => callback(false).unwrap_or(0));
vm_helper!(set_retval(v, _, _, _, _) => unsafe { override_value(0, v) });
pub unsafe extern "C" fn get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let h = some_or_return!(unsafe { stack_map(algorithms::map_fd(map)) }, -EINVAL);
    let skip = (flags as usize & 255).min(n as usize);
    let frames = some_or_return!(frames.get(skip..n as usize), -EINVAL);
    stack_trace::fill(&h, frames, flags)
}
pub unsafe extern "C" fn bpftime_get_stack(
    _: u64,
    addr: u64,
    size: usize,
    flags: u64,
    _: u64,
) -> i64 {
    let dst = addr as Data;
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    if !size.is_multiple_of(8) {
        unsafe { dst.write_bytes(0, size) };
        return -EINVAL;
    }
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let skip = flags as usize & 255;
    let len = size.min((n as usize).saturating_sub(skip) * 8);
    if len > 0 {
        unsafe { copy_nonoverlapping(frames.as_ptr().add(skip).cast(), dst, len) };
    }
    if len < size {
        unsafe { dst.add(len).write_bytes(0, size - len) };
    }
    return_if!(n > 0 && skip > n as usize, -EFAULT);
    len as i64
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
pub(crate) unsafe extern "C" fn xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    return_if!(p.is_null(), -EINVAL);
    let [data, end, _, _, lo, hi] = unsafe { p.read_unaligned() };
    let start = some_or_return!(helpers::head(data, end, lo, hi, delta), -EINVAL);
    if start < lo {
        return_if!(lo == 0, -EINVAL);
        unsafe { copy(data as Key, lo as Data, (end - data) as usize) };
    }
    unsafe { p.cast::<u64>().write_unaligned(start.max(lo)) };
    0
}
pub(crate) unsafe extern "C" fn xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    return_if!(p.is_null(), -EINVAL);
    let [data, end, _, _, lo, hi] = unsafe { p.read_unaligned() };
    let next = some_or_return!(helpers::tail(data, end, lo, hi, delta), -EINVAL);
    if delta > 0 {
        return_if!(end == 0, -EINVAL);
        unsafe { core::ptr::write_bytes(end as Data, 0, delta as usize) };
    }
    unsafe { p.cast::<u64>().add(1).write_unaligned(next) };
    0
}

// Backends own 183/184/186. Shared IDs also require a matching address.
pub(crate) extern "C" fn signal_safe(id: u32, p: *const c_void) -> bool {
    match id {
        183 | 184 | 186 => true,
        173 => p == get_func_ip as _,
        174 => p == get_attach_cookie as _,
        58 => p == override_value as _,
        187 => p == set_retval as _,
        _ => false,
    }
}
record! { HelperEntry { id: u32, name: Name, func: *const () } }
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
                func: $f as *const (),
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

#[cold]
pub(crate) fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}
#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    let rc = unsafe { apply(algorithms::map_fd(map), op, k as _, v as _, flags, false) };
    algorithms::map_result(rc, host_errno)
}
vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) =>
    (unsafe { lookup(algorithms::map_fd(m), k as Key, false) }) as u64);
vm_helper!(pub(crate) map_lookup_percpu_elem(m, k, c, _, _) =>
    (unsafe { map_lookup_percpu(algorithms::map_fd(m), k as Key, u32::try_from(c).unwrap_or(u32::MAX)) }) as u64);
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => unsafe { map_op(1, m, k, v, f) });
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => unsafe { map_op(2, m, k, 0, 0) });
vm_helper!(map_push_elem(m, v, f, _, _) => unsafe { map_op(5, m, v, v, f) });
vm_helper!(map_pop_elem(m, v, _, _, _) => unsafe { map_op(7, m, v, v, 0) });
vm_helper!(map_peek_elem(m, v, _, _, _) => unsafe { map_op(6, m, v, v, 0) });

// The BPF helper exposes only success or -1, even for detailed runtime errors.
fn perf_output_result(rc: i32) -> u64 {
    u64::from(rc < 0).wrapping_neg()
}

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
vm_helper!(pub bpf_perf_event_output(_, m, _, d, sz) => {
    let fd = algorithms::map_fd(m);
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let ty = map_type(fd);
    let (data, size) = (d as Key, sz as usize);
    #[cfg(target_os = "linux")]
    return_if!(ty == 1004, perf_output_result(unsafe { bpftime_shared_perf_event_output(fd, data, size) }));
    return_if!(ty != 4, u64::MAX);
    let cpu = bpftime_get_perf_output_cpu() as usize;
    let slots = some_or_return!(unsafe { map_slab(fd) }.and_then(|m| m.descriptors(ty)), u64::MAX);
    let event = some_or_return!(slots.get(cpu), u64::MAX).load(Acquire);
    perf_output_result(unsafe { bpftime_perf_event_output(event, data, size) })
});
vm_helper!(pub(crate) ringbuf_output(rb, data, size, flags, _) => {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let Ok(buf) = (unsafe { ring_reserve(algorithms::map_fd(rb), size) }) else { return u64::MAX };
    if size != 0 {
        unsafe { core::ptr::copy(data as Key, buf, size as usize) };
    }
    unsafe { publish_record(buf.sub(HEADER).cast(), 0) };
    0
});
vm_helper!(pub(crate) ringbuf_reserve(rb, size, _, _, _) =>
    unsafe { ring_reserve(algorithms::map_fd(rb), size) }.unwrap_or(null_mut()) as u64);
// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    let (base, len) = some_or_return!(segment::state_mapping(), INVALID as u64);
    let off = (data as usize)
        .wrapping_sub(base.addr())
        .wrapping_sub(HEADER);
    let header = some_or_return!(sys::span::<u64>(base, len, off, HEADER), INVALID as u64);
    let fd = unsafe { header.cast::<i32>().add(1).read() };
    unsafe { bpftime_ringbuf_submit(fd, header.add(1).cast(), discard) };
    0
}
vm_helper!(pub(crate) ringbuf_submit(data, _, _, _, _) => unsafe { commit(data, 0) });
vm_helper!(pub(crate) ringbuf_discard(data, _, _, _, _) => unsafe { commit(data, 1) });
vm_helper!(pub(crate) ringbuf_query(rb, flags, _, _, _) => {
    let r = ring_view(algorithms::map_fd(rb));
    return_if!(r.data.is_null(), 0);
    shm::ring::query(unsafe { sys::atom64(r.tail) }, unsafe { sys::atom64(r.head) }, r.cap, flags)
});

pub fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = some_or_return!(platform::tls(), 0);
    let b = t.cpu.get();
    return_if!((0..n).contains(&b), b);
    let cpu = platform::current_cpu(t);
    return_if!((0..n).contains(&cpu), cpu);
    b.max(0) % n
}
pub fn override_vcpu(vcpu: i32) -> (i32, bool) {
    let t = some_or_return!(platform::tls(), (-1, false));
    let old = (t.cpu.get(), t.leased.get());
    if vcpu >= 0 {
        t.cpu.set(vcpu);
        t.leased.set(false);
    }
    old
}
pub fn restore_vcpu((cpu, leased): (i32, bool)) {
    let Some(t) = platform::tls() else { return };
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
            let off = crate::btf::FSBASE as u32;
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
                &(0xf9400000u32 | ((crate::btf::TP_VALUE as u32 / 8) << 10)).to_le_bytes()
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

type Callback = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;

vm_helper!(__ebpf_call_find_ufunc_id(name, _, _, _, _) => {
    return_if!(name == 0, u64::MAX);
    ufunc::find(|i| unsafe { *(name as Key).add(i) }) as u64
});
vm_helper!(__ebpf_call_ufunc_dispatcher(id, args, _, _, _) => {
    // Trusted BPF argument words and the registered five-register C ABI.
    ufunc::dispatch(
        id,
        args != 0,
        |i| unsafe { (args as Key).cast::<u64>().add(i).read_unaligned() },
        |p, [a, b, c, d, e]| (unsafe { core::mem::transmute::<Ptr, Callback>(p)(a, b, c, d, e) }) as u64,
    )
});
