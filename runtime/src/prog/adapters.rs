// SPDX-License-Identifier: MIT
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
        let id = local_identity();
        (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]);
        return 0;
    }
    core::ptr::write_bytes(dst as *mut u8, 0, size as usize);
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
pub(crate) unsafe extern "C" fn strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    return_if!(a.is_null() || b.is_null(), -sys::EINVAL);
    algorithms::strncmp(size as usize, |i| (*a.add(i), *b.add(i)))
}
// One snapshot per outer event, shared by nested tail calls. The backing
// bytes live only for this call instead of reserving 512 bytes in every slot.
pub(crate) unsafe fn with_window<T>(run: impl FnOnce() -> T) -> T {
    let t = tls();
    if t.is_null() {
        return run();
    }
    let mut window: ProbeWindow = core::mem::zeroed();
    let saved = (&raw mut (*t).window).replace(&raw mut window);
    let result = run();
    (*t).window = saved;
    result
}
#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(window: *mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let c = &*config_ptr();
    let bytes = c.probe_read_window_bytes.min(512);
    let pre = c.probe_read_lookbehind_bytes.min(bytes);
    let w = &mut *window;
    let direct = || probe_copy(0, dst, src, size, false);
    return_if!(bytes == 0, direct());
    if let Some(hit) = w.hit(src, size) {
        copy_nonoverlapping(hit.as_ptr(), dst as *mut u8, size);
        return 0;
    }
    w.refill(bytes as usize, pre as usize, src, size, |buf, behind| {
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
pub(super) unsafe fn format_output(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
    trace: bool,
) -> i64 {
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
pub(crate) unsafe extern "C" fn trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    format_output(0, size, fmt, data, len, true) as u64
}
vm_helper!(pub(crate) snprintf(dst, size, fmt, data, len) =>
    format_output(dst, size, fmt, data, len, false) as u64);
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
    let state = &raw mut (*t).random;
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
pub(crate) unsafe fn sample() -> Option<&'static PerfSample> {
    tls().as_ref()?.sample.as_ref()
}
unsafe fn sample_clock(clock: impl FnOnce() -> u64) -> u64 {
    sample()
        .map(|s| s.ktime_ns)
        .filter(|&ns| ns != 0)
        .unwrap_or_else(clock)
}
vm_helper!(ktime_get_tai_ns(_, _, _, _, _) => clock(if cfg!(target_os = "linux") { 11 } else { 0 }));
pub(crate) unsafe fn local_identity() -> u64 {
    let t = tls();
    let pid = (local_pid() as u64) << 32;
    return_if!(t.is_null(), pid | sys::helpers::tid() as u64);
    return_if!((*t).caller != 0, pid | (*t).caller as u64);
    if (*t).tid == 0 || !PROCESS.fork_ready.load(Ordering::Relaxed) {
        (*t).tid = sys::helpers::tid();
    }
    pid | (*t).tid as u64
}
vm_helper!(pub(crate) get_current_pid_tgid(_,_,_,_,_) => identity());
pub unsafe fn identity() -> u64 {
    if let Some(s) = sample().filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    let id = local_identity();
    #[cfg(target_os = "linux")]
    {
        let t = tls();
        return_if!(t.is_null() || (*t).caller != 0, id);
        if (*t).host_tid == 0 || !PROCESS.fork_ready.load(Ordering::Relaxed) {
            let root = &raw const (*agent_config()).host_procfs;
            let id = helpers::identity::translate(&*root.cast::<[u8; 1024]>(), id);
            return_if!(!PROCESS.fork_ready.load(Ordering::Relaxed), id);
            (*t).host_tid = id as u32;
        }
        (u64::from(PROCESS.host_pid.load(Acquire)) << 32) | u64::from((*t).host_tid)
    }
    #[cfg(target_os = "macos")]
    id
}
pub use sys::task::current as current_task;
vm_helper!(get_current_task(_,_,_,_,_) => current_task());

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    let path = PROCESS.path.get().cast();
    let mut name = sample().map_or(null_mut(), |s| s.comm.cast_mut());
    return_if!(dst.is_null(), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    return_if!(size == 0, -EINVAL);
    let mut fallback = [0u8; 32];
    if name.is_null() {
        name = PROCESS.comm.load(Acquire);
    }
    if name.is_null() {
        name = match PROCESS
            .comm
            .compare_exchange(null_mut(), path, Acquire, Acquire)
        {
            Ok(_) => {
                let p = read_comm(path, 4097).cast_mut();
                PROCESS.comm.store(p, Release);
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
vm_helper!(pub(crate) get_current_comm(dst,n,_,_,_) => comm(dst as *mut c_char,n as usize) as u64);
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
    let stub = algorithms::tp_stub(src);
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
    let t = some_or_return!(tls().as_ref(), read_memory(0, dst, src, n, checked_read()));
    return_if!(!t.iter.is_null(), probe_copy(0, dst, src, n, false));
    #[cfg(target_os = "linux")]
    let (pid, src) = {
        // A replay's task and stack are local even when its PID is remote.
        let task = core::ptr::from_ref(&t.task) as usize;
        let stack = crate::ZERO_STACK.as_ptr() as usize;
        if helpers::contains(task, size_of::<TaskStruct>(), src, n)
            || helpers::contains(stack, sys::task::SIZE, src, n)
        {
            return read_memory(0, dst, src, n, check_destination());
        }
        match t.sample.as_ref() {
            Some(s) if s.pid > 0 => {
                if !s.stack_data.is_null() && helpers::contains(s.stack_rsp, s.stack_len, src, n) {
                    (0, s.stack_data as usize + (src - s.stack_rsp))
                } else {
                    (s.pid, src)
                }
            }
            _ if checked_read() && !t.window.is_null() => {
                return probe_window(t.window, dst, src, n)
            }
            _ => (0, src),
        }
    };
    #[cfg(target_os = "macos")]
    let pid = 0;
    read_memory(pid, dst, src, n, checked_read())
}
vm_helper!(probe_read(dst,n,src,_,_) => probe(dst as usize,n as usize,src as usize) as u64);
#[forbid(unsafe_code)]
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
    let t = tls();
    return_if!(
        t.is_null() || !(*t).sample.is_null() || !(*t).iter.is_null(),
        -sys::EPERM
    );
    if let Some(w) = (*t).window.as_mut() {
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
    if matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0")) {
        copy(src as *const u8, dst as *mut u8, n);
        return 0;
    }
    probe_copy(0, dst, src, n, true)
}
pub(crate) unsafe fn probe_read_str(dst: Data, n: usize, src: Key) -> i64 {
    return_if!(dst.is_null() || src.is_null(), -EINVAL);
    algorithms::read_str(n, |i| *src.add(i), |i, b| dst.add(i).write(b))
}
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    return_if!(n == 0, 0);
    if synthetic(src as usize) {
        return probe_string(dst, n, src as usize, false, check_destination());
    }
    if tls().as_ref().is_some_and(|t| !t.iter.is_null()) {
        return probe_string(dst, n, src as usize, true, true);
    }
    let sample = sample();
    if !checked_read() && sample.is_none_or(|s| s.pid <= 0) {
        return probe_read_str(dst as Data, n, src as Key);
    }
    let exact = sample.is_none() && !callback_active();
    probe_string(dst, n, src as usize, exact, checked_read())
}
vm_helper!(tail_call(ctx, array, index, _, _) =>
    super::tail::run(ctx, algorithms::map_fd(array), index as i32) as u64);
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
pub(crate) unsafe extern "C" fn xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let start = some_or_return!(helpers::head(data, end, lo, hi, delta), -EINVAL);
    if start < lo {
        copy(data as *const u8, lo as *mut u8, (end - data) as usize);
    }
    p.cast::<u64>().write_unaligned(start.max(lo));
    0
}
pub(crate) unsafe extern "C" fn xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let next = some_or_return!(helpers::tail(data, end, lo, hi, delta), -EINVAL);
    if delta > 0 {
        core::ptr::write_bytes(end as *mut u8, 0, delta as usize);
    }
    p.cast::<u64>().add(1).write_unaligned(next);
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
type Address = unsafe extern "C" fn();
record! { HelperEntry { id: u32, name: Name, func: Address } }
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

#[cold]
pub(crate) fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}
#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    let rc = apply(algorithms::map_fd(map), op, k as _, v as _, flags, false);
    algorithms::map_result(rc, host_errno)
}
vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) =>
    lookup(algorithms::map_fd(m), k as *const u8, false) as u64);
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
    let slot = lookup(fd, (&raw const cpu).cast(), false).cast::<core::sync::atomic::AtomicI32>();
    return_if!(slot.is_null() || !slot.is_aligned(), u64::MAX);
    let event = (*slot).load(core::sync::atomic::Ordering::Acquire);
    perf_output_result(bpftime_perf_event_output(event, data, size))
}
vm_helper!(pub(crate) ringbuf_output(rb, data, size, flags, _) => {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let buf = ring_reserve(algorithms::map_fd(rb), size).unwrap_or(null_mut());
    return_if!(buf.is_null(), u64::MAX);
    if size != 0 {
        core::ptr::copy(data as *const u8, buf, size as usize);
    }
    publish_record(buf.sub(HEADER).cast(), 0);
    0
});
vm_helper!(pub(crate) ringbuf_reserve(rb, size, _, _, _) =>
    ring_reserve(algorithms::map_fd(rb), size).unwrap_or(null_mut()) as u64);
// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    let sample = data as *mut u8;
    return_if!(sample.is_null() || !data.is_multiple_of(8), INVALID as u64);
    let (base, len) = some_or_return!(segment::state_mapping(), INVALID as u64);
    let offset = sample.addr().wrapping_sub(base.addr());
    return_if!(!(HEADER..=len).contains(&offset), INVALID as u64);
    let fd = base.add(offset - size_of::<i32>()).cast::<i32>().read();
    bpftime_ringbuf_submit(fd, sample, discard);
    0
}
vm_helper!(pub(crate) ringbuf_submit(data, _, _, _, _) => commit(data, 0));
vm_helper!(pub(crate) ringbuf_discard(data, _, _, _, _) => commit(data, 1));
pub(crate) unsafe extern "C" fn ringbuf_query(rb: u64, flags: u64, _: u64, _: u64, _: u64) -> u64 {
    let r = ring_view(algorithms::map_fd(rb));
    return_if!(r.data.is_null(), 0);
    shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags)
}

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
