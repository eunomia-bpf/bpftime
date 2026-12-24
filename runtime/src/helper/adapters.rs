// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! VM register adapters. Pointers encoded in registers require verified spans.
use super::{algorithms, pair, ufunc, valid_buffer};
use crate::{
    logger,
    map::{ringbuf::HEADER, stack_trace, Data, Key},
    shm::{self, segment},
    sys::{self, platform, EFAULT, EINVAL},
    *,
};
use algorithms::{map_fd, STUB_SIZE};
use core::ptr::{copy, copy_nonoverlapping};
use core::sync::atomic::Ordering::*;
#[cfg(target_os = "linux")]
use sys::os::{procfs, transfer};
use sys::task::{active as callback_active, ProbeWindow};

// Helpers that ignore all five registers need no verified inputs.
macro_rules! vm_helper {
    ($name:ident => $body:expr) => {
        pub(crate) extern "C" fn $name(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 { $body }
    };
    ($vis:vis $name:ident($a:tt, $b:tt, $c:tt, $d:tt, $e:tt) => $body:expr) => {
        $vis unsafe extern "C" fn $name($a: u64, $b: u64, $c: u64, $d: u64, $e: u64) -> u64 {
            $body
        }
    };
}
pub(crate) use vm_helper;

vm_helper!(pub(crate) get_ns_current_pid_tgid(_dev, _ino, dst, size, _) => {
    // Clear the verified output on invalid size or namespace.
    return_if!(dst == 0 || !valid_buffer(dst, size), -EINVAL as u64);
    #[cfg(target_os = "linux")]
    if size == 8 && _ino == procfs::pid_namespace() && _ino != u64::MAX
        && _dev == PROCESS.dev.load(Relaxed)
    {
        let id = unsafe { local_identity() };
        unsafe { (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]) };
        return 0;
    }
    unsafe { (dst as Data).write_bytes(0, size as usize) };
    return_if!(cfg!(target_os = "macos") && size == 8, -sys::EOPNOTSUPP as u64);
    INVALID as u64
});

pub fn clock(id: i32) -> u64 {
    sys::os::clock(id).unwrap_or(0)
}

vm_helper!(ktime_get_boot_ns => {
    #[cfg(target_os = "linux")]
    return sys::os::clock(7).unwrap_or_else(|| clock(sys::os::MONOTONIC));
    #[cfg(target_os = "macos")]
    clock(sys::os::MONOTONIC)
});
vm_helper!(get_current_uid_gid => PROCESS.uid_gid());
vm_helper!(get_smp_processor_id => my_sched_getcpu().max(0) as u64);

#[cold]
fn prng_seed(state: &u64) -> u64 {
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
    sys::os::seed(hw ^ core::ptr::from_ref(state) as u64, &raw const hw as u64)
}

// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
unsafe fn word<T: Copy>(addr: u64, i: usize) -> T {
    unsafe { (addr as *const T).add(i).read_unaligned() }
}

pub(crate) unsafe extern "C" fn csum_diff(
    from: Key,
    from_size: i32,
    to: Key,
    to_size: i32,
    seed: i32,
) -> i64 {
    return_if!((from_size | to_size) & 3 != 0, -EINVAL);
    let words = |p: Key, len: i32| {
        let count = if p.is_null() { 0 } else { len.max(0) / 2 };
        (0..count).map(move |i| unsafe { word::<u16>(p as u64, i as usize) })
    };
    let sum = words(from, from_size).map(|v| !v).chain(words(to, to_size));
    let result = sum.fold(seed, |s, w| s.wrapping_add(w as i32));
    return_if!(result < 0, -EINVAL);
    result as i64
}

pub(crate) unsafe extern "C" fn strncmp(a: Key, size: u64, b: Key) -> i64 {
    return_if!(a.is_null() || b.is_null(), -EINVAL);
    // Amortize the length check without loading past a NUL at a page boundary.
    let compare = |i| {
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        (x == 0 || x != y).then_some(x as i64 - y as i64)
    };
    let end = size as usize & !3;
    (0..end)
        .step_by(4)
        .find_map(|i| (i..i + 4).find_map(compare))
        .or_else(|| (end..size as usize).find_map(compare))
        .unwrap_or(0)
}

// One snapshot per outer event, shared by nested tail calls. The backing
// bytes live only for this call instead of reserving 512 bytes in every slot.
pub(crate) fn with_window<T>(run: impl FnOnce() -> T) -> T {
    let t = tls();
    return_if!(t.is_null(), run());
    let mut window = ProbeWindow {
        base: 0,
        len: 0,
        prev: 0,
        storage: [0; 512],
    };
    let saved = unsafe { (&raw mut (*t).window).replace(&raw mut window) };
    let result = run();
    unsafe { (*t).window = saved };
    result
}

// Stack walks repeatedly read adjacent words. Only the current outer
// callback (including nested tail calls) may reuse this snapshot. Stores
// outside probe_write_user need not be visible until the next event.
#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(w: &mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let c = unsafe { &*config_ptr() };
    let bytes = w.storage.len().min(c.probe_read_window_bytes as usize);
    let direct = || unsafe { probe_copy(0, dst, src, size, false) };
    return_if!(bytes == 0, direct());
    let prev = core::mem::replace(&mut w.prev, src);
    if helper::contains(w.base, w.len, src, size) {
        let hit = w.storage.as_ptr().wrapping_add(src - w.base);
        return unsafe { transfer_local(dst, hit as usize, size, false, false) };
    }

    // Widen only within this 4 KiB page. Oversized and straddling
    // reads fall back to a single exact transfer.
    w.len = 0;
    let page = src & 4095;
    return_if!(size > bytes || size > 4096 - page, direct());
    let pre = bytes.min(c.probe_read_lookbehind_bytes as usize);
    let reverse = src < prev && pre != 0;
    let bias = if reverse { bytes - pre } else { pre };
    let behind = bias.min(page).min(bytes - size);
    let fetch = bytes.min(4096 - page + behind);
    w.base = src - behind;
    // Keep the syscall and its iovecs off the stack on hits.
    unsafe { refill(w, dst, size, behind, fetch) }
}

#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn refill(w: &mut ProbeWindow, dst: usize, size: usize, behind: usize, fetch: usize) -> i64 {
    // Land the requested bytes through the kernel so a bad destination
    // fails the fill. Complete the snapshot only after that succeeded.
    let base = w.storage.as_mut_ptr() as usize;
    let end = behind + size;
    let local = [[base, behind], [dst, size], [base + end, fetch - end]];
    let got = unsafe { transfer(local_pid(), &local, [w.base, fetch], false) };
    return_if!(got < end || got > fetch, -EFAULT);
    unsafe { copy_nonoverlapping(dst as Key, w.storage.as_mut_ptr().add(behind), size) };
    w.len = got;
    0
}

// Unchecked transfers require live spans and may overlap.
unsafe fn transfer_local(dst: usize, src: usize, n: usize, checked: bool, write: bool) -> i64 {
    return_if!(checked, unsafe { probe_copy(0, dst, src, n, write) });
    unsafe { copy(src as Key, dst as Data, n) };
    0
}

// A failed read may also mean the destination is inaccessible.
pub(super) unsafe fn clear_fault(dst: usize, size: usize, checked: bool) -> i64 {
    let zeros = ZERO_STACK.as_ptr() as usize;
    for i in (0..size).step_by(sys::task::SIZE) {
        let n = sys::task::SIZE.min(size - i);
        let rc = unsafe { transfer_local(dst + i, zeros, n, checked, true) };
        return_if!(rc != 0, rc);
    }
    -EFAULT
}

unsafe fn probe_string(dst: usize, size: usize, src: usize, trace: bool) -> i64 {
    return_if!(size == 0, 0);
    let stub = synthetic(src);
    // Exact trace reads and synthetic strings need no replay context.
    let t = unsafe { (!trace && !stub).then(tls).and_then(|p| p.as_ref()) };
    let iter = t.is_some_and(|t| !t.iter.is_null());
    let sample = t.and_then(|t| unsafe { t.sample.as_ref() });
    let checked = !trace
        && if stub {
            check_destination()
        } else {
            iter || checked_read()
        };

    if !trace && !stub && !checked && sample.is_none_or(|s| s.pid <= 0) {
        return_if!(dst == 0 || src == 0, -EINVAL);
        // Unchecked local strings may overlap. Stop at NUL without reading the last byte.
        return unsafe { copy_string(dst as Data, src as Key, size, false) } as i64;
    }
    return_if!(dst < 4096 || synthetic(dst), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    // Check for NUL before crossing even the shortest synthetic window.
    let exact = trace || stub || iter || sample.is_none() && !callback_active();
    let page = if stub { STUB_SIZE } else { 4096 };
    let mut scratch = [0u8; 256];

    let mut copied = 0;
    let fault = || unsafe { clear_fault(dst, size, checked) };
    loop {
        // Never touch the next page before checking this one for NUL.
        let addr = some_or_return!(src.checked_add(copied), fault());
        let buf = scratch.as_mut_ptr() as usize;
        let left = (size - copied).min(scratch.len());
        let n = left.min(page - addr % page);
        // All three paths write only the supplied scratch buffer.
        let rc = unsafe {
            match (stub, exact) {
                (true, _) => synthetic_read(buf, n, addr, false),
                (_, true) => probe_copy(0, buf, addr, n, false),
                _ => probe(buf, n, addr),
            }
        };
        return_if!(rc != 0, fault());
        let chunk = some_or_return!(scratch.get_mut(..n), -EFAULT);
        if copied + n == size {
            *some_or_return!(chunk.last_mut(), -EFAULT) = 0;
        }
        let nul = chunk.iter().position(|&b| b == 0);
        let len = nul.map_or(n, |i| i + 1);
        let src = chunk.as_ptr() as usize;
        let rc = unsafe { transfer_local(dst + copied, src, len, checked, true) };
        return_if!(rc != 0, rc);
        copied += len;
        return_if!(nul.is_some(), copied as i64);
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    safe fn getprogname() -> Name;
}

// BPF supplies readable format/argument storage and a writable destination.
// Never borrow potentially shared, unaligned argument words as a Rust slice.
pub(super) fn valid_args(len: u64) -> bool {
    len <= 96 && len.is_multiple_of(8)
}

unsafe fn format_output(dst: u64, size: u64, fmt: u64, data: u64, len: u64, trace: bool) -> i64 {
    let mut buf = [0u8; 1024];
    let bound = size.min(buf.len() as u64);
    let limit = if trace { bound } else { isize::MAX as u64 };
    return_if!(!valid_buffer(fmt, limit), -EINVAL);
    return_if!(!trace && !valid_buffer(dst, size), -EINVAL);
    return_if!(!valid_args(len) || !valid_buffer(data, len), -EINVAL);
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
        let mut input = 0..limit as usize;
        let bytes = input.by_ref().map(|i| unsafe { word(fmt, i) });
        let args = (0..len as usize / 8).map(|i| unsafe { word(data, i) });
        let string = |arg: u64, buf: &mut [u8]| {
            let p = buf.as_mut_ptr() as usize;
            let n = unsafe { probe_string(p, buf.len(), arg as usize, trace) };
            alias |= n > 0 && overlaps(arg, n as u64);
            (n - 1).max(0) as usize
        };
        status!(helper::render(bytes, args, trace, string, |b, n| {
            if n != 0 && used < available {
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
            return_if!(alias || overlaps(fmt, input.start as u64), -EINVAL);
            out = dst;
            available = cap;
            continue;
        }
        if size != 0 {
            unsafe { copy_padded(dst, n + 1, out, n) };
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
pub(crate) use super::iter::{copy_from_user_task, seq_printf, seq_write};
use sys::os::probe_copy;
#[cfg(not(target_os = "linux"))]
vm_helper!(seq_write => -sys::EOPNOTSUPP as u64);

vm_helper!(pub(crate) get_prandom_u32(_, _, _, _, _) => {
    let t = tls();
    return_if!(t.is_null(), 0);
    let state = unsafe { &mut (*t).random };
    if *state == 0 {
        *state = prng_seed(state);
    }
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545F4914F6CDD1D) as u32 as u64
});

vm_helper!(ktime_get_ns => sample_clock(sys::os::MONOTONIC));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(ktime_get_coarse_ns => sample_clock(6));

pub(crate) unsafe fn sample() -> Option<&'static PerfSample> {
    unsafe { tls().as_ref()?.sample.as_ref() }
}
fn sample_clock(id: i32) -> u64 {
    let ns = unsafe { sample() }.map_or(0, |s| s.ktime_ns);
    return_if!(ns != 0, ns);
    clock(id)
}
vm_helper!(ktime_get_tai_ns => clock(if cfg!(target_os = "linux") { 11 } else { 0 }));

pub(crate) unsafe fn local_identity() -> u64 {
    unsafe { pid_tgid(false) }
}
vm_helper!(pub(crate) get_current_pid_tgid(_, _, _, _, _) => unsafe { identity() });
pub unsafe fn identity() -> u64 {
    unsafe { pid_tgid(true) }
}

unsafe fn pid_tgid(translate: bool) -> u64 {
    // The calling thread owns these fields. Keep no borrow across a TID lookup.
    if translate {
        if let Some(s) = unsafe { sample() }.filter(|s| s.pid > 0) {
            return pair(s.pid as u32, s.tid as u32);
        }
    }
    let t = tls();
    let pid = local_pid() as u32;
    return_if!(t.is_null(), pair(pid, sys::os::tid()));
    let cache = PROCESS.fork_ready.load(Relaxed);
    let caller = unsafe { (*t).caller };
    return_if!(caller != 0, pair(pid, caller));
    let mut tid = unsafe { (*t).tid };
    if tid == 0 || !cache {
        tid = sys::os::tid();
        unsafe { (*t).tid = tid };
    }
    let id = pair(pid, tid);
    #[cfg(target_os = "linux")]
    if translate {
        let tid = unsafe { (*t).host_tid };
        return_if!(tid != 0 && cache, pair(PROCESS.host_pid.load(Acquire), tid));
        let root = unsafe { &*(&raw const (*agent_config()).host_procfs).cast::<[u8; 1024]>() };
        let id = helper::identity::translate(root, id, cache);
        return_if!(!cache, id);
        unsafe { (*t).host_tid = id as u32 };
        return id;
    }
    id
}

pub use sys::task::current as current_task;
vm_helper!(get_current_task => current_task());

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    return_if!(dst.is_null(), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    return_if!(size == 0, -EINVAL);
    let cache = &PROCESS.comm;
    let replay = unsafe { sample() }.filter(|s| !s.comm.is_null());
    let mut name = replay.map_or_else(|| cache.load(Acquire), |s| s.comm.cast_mut());
    #[cfg(target_os = "macos")]
    if name.is_null() {
        name = getprogname().cast_mut();
        cache.store(name, Release);
    }
    #[cfg(target_os = "linux")]
    {
        let path = PROCESS.path.get().cast::<c_char>();
        if name.is_null() {
            if let Err(p) = cache.compare_exchange(null_mut(), path, Acquire, Acquire) {
                name = p;
            } else {
                // The CAS reserves this fixed buffer until the release store.
                let nr = if sys::os::X86 { 267 } else { 78 }; // readlinkat
                let n = unsafe { sys::os::at(nr, c"/proc/self/exe", path as usize, 4096) } as usize;
                if n < 4096 {
                    let bytes = unsafe { &mut *PROCESS.path.get() };
                    bytes[n] = 0;
                    let slash = bytes[..n].iter().rposition(|&b| b == b'/' as c_char);
                    name = path.wrapping_add(slash.map_or(0, |i| i + 1));
                }
                cache.store(name, Release);
            }
        }
        if name == path {
            let mut buf = [0; 31];
            let read = procfs::proc_reader(c"/proc/self/comm").map_or(0, |mut read| read(&mut buf));
            let n = read - usize::from(buf.get(read.wrapping_sub(1)) == Some(&b'\n'));
            unsafe { copy_padded(dst.cast(), size, buf.as_ptr(), n.min(size - 1)) };
            return_if!(read == 0, -sys::ENOENT);
            return 0;
        }
    }
    unsafe { copy_string(dst.cast(), name.cast(), size, true) };
    return_if!(name.is_null(), -sys::ENOENT);
    0
}

unsafe fn copy_string(dst: Data, src: Key, size: usize, pad: bool) -> usize {
    let occupied = |&i: &usize| !src.is_null() && unsafe { *src.add(i) } != 0;
    let n = (0..size - 1).take_while(occupied).count();
    unsafe { copy_padded(dst, if pad { size } else { n + 1 }, src, n) };
    n + 1
}

// Zero-fill any unused output, including the terminator of a command name.
unsafe fn copy_padded(dst: Data, size: usize, src: Key, len: usize) {
    if len != 0 && !core::ptr::eq(src, dst) {
        unsafe { copy(src, dst, len) };
    }
    if len < size {
        unsafe { dst.add(len).write_bytes(0, size - len) };
    }
}

vm_helper!(pub(crate) get_current_comm(dst, n, _, _, _) =>
    (unsafe { comm(dst as _, n as usize) }) as u64);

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
    let offset = src % STUB_SIZE;
    let instruction = match src - offset {
        // mov %rsi, disp32(%rdi)
        algorithms::FSBASE => 0xb78948 | ((crate::btf::FSBASE as u64) << 24),
        // ldr x0, [x0, #imm12 * 8]
        algorithms::TLS_SET => 0xf940_0000 | ((crate::btf::TP_VALUE as u64 / 8) << 10),
        _ => return -EFAULT,
    };
    return_if!(n > STUB_SIZE - offset, -EFAULT);
    let mut stub = [0u8; STUB_SIZE];
    stub[..8].copy_from_slice(&instruction.to_le_bytes());
    unsafe { transfer_local(dst, stub.as_ptr() as usize + offset, n, checked, false) }
}

fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}

pub unsafe fn probe(dst: usize, n: usize, src: usize) -> i64 {
    return_if!(n == 0, 0);
    let valid = |p: usize| valid_buffer(p as u64, n as u64);
    return_if!(!valid(src) || !valid(dst), -EFAULT);
    if synthetic(src) {
        return unsafe { synthetic_read(dst, n, src, check_destination()) };
    }
    let read = |addr, checked| unsafe { transfer_local(dst, addr, n, checked, false) };
    let t = some_or_return!(unsafe { tls().as_ref() }, read(src, checked_read()));
    return_if!(!t.iter.is_null(), read(src, true));
    #[cfg(target_os = "linux")]
    {
        // A replay's task and stack remain local even for a remote PID.
        let task = core::ptr::from_ref(&t.task) as usize;
        let stack = crate::ZERO_STACK.as_ptr() as usize;
        if helper::contains(task, size_of::<TaskStruct>(), src, n)
            || helper::contains(stack, sys::task::SIZE, src, n)
        {
            return read(src, check_destination());
        }
        if let Some(s) = unsafe { t.sample.as_ref() }.filter(|s| s.pid > 0) {
            if s.stack_data.is_null() || !helper::contains(s.stack_rsp, s.stack_len, src, n) {
                return unsafe { probe_copy(s.pid, dst, src, n, false) };
            }
            let local = s.stack_data as usize + (src - s.stack_rsp);
            return read(local, checked_read());
        }
        if let Some(w) = unsafe { t.window.as_mut() }.filter(|_| checked_read()) {
            return unsafe { probe_window(w, dst, src, n) };
        }
    }
    read(src, checked_read())
}

vm_helper!(pub(crate) probe_read(dst, n, src, _, _) =>
    (unsafe { probe(dst as usize, n as usize, src as usize) }) as u64);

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
    return_if!(overlaps(dst, n, &sys::task::THREADS), -EFAULT);
    return_if!(overlaps(dst, n, &PROCESS), -EFAULT);
    let checked = !matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0"));
    unsafe { transfer_local(dst, src, n, checked, true) }
}

pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    unsafe { probe_string(dst, n, src as usize, false) }
}

vm_helper!(get_func_ip => callback(true).unwrap_or(0));
vm_helper!(get_attach_cookie => callback(false).unwrap_or(0));
vm_helper!(pub(crate) set_retval(v, _, _, _, _) => unsafe { override_value(0, v) });

pub unsafe extern "C" fn get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut buf = [0; 127];
    let n = walk_stack(&mut buf);
    return_if!(n < 0, n as i64);
    let skip = (flags as usize & 255).min(n as usize);
    let frames = some_or_return!(buf.get(skip..n as usize), -EINVAL);
    let h = some_or_return!(unsafe { stack_map(map_fd(map)) }, -EINVAL);
    stack_trace::fill(&h, frames, flags)
}

pub unsafe extern "C" fn bpftime_get_stack(
    _: u64,
    addr: u64,
    size: usize,
    flags: u64,
    _: u64,
) -> i64 {
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(addr, size as u64), -EFAULT);
    let dst = addr as Data;
    if !size.is_multiple_of(8) {
        unsafe { dst.write_bytes(0, size) };
        return -EINVAL;
    }
    let mut buf = [0; 127];
    let n = walk_stack(&mut buf);
    return_if!(n < 0, n as i64);
    let skip = flags as usize & 255;
    let len = size.min((n as usize).saturating_sub(skip) * 8);
    unsafe { copy_padded(dst, size, buf.as_ptr().wrapping_add(skip).cast(), len) };
    return_if!(n > 0 && skip > n as usize, -EFAULT);
    len as i64
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
type Packet = *mut [u64; 6];

pub(crate) unsafe extern "C" fn xdp_adjust_head(p: Packet, delta: i32) -> i64 {
    unsafe { adjust(p, delta, false) }
}

pub(crate) unsafe extern "C" fn xdp_adjust_tail(p: Packet, delta: i32) -> i64 {
    unsafe { adjust(p, delta, true) }
}

unsafe fn adjust(p: Packet, delta: i32, tail: bool) -> i64 {
    return_if!(p.is_null(), -EINVAL);
    let [data, end, _, _, lo, hi] = unsafe { p.read_unaligned() };
    let old = if tail { end } else { data };
    let next = some_or_return!(old.checked_add_signed(delta.into()), -EINVAL);
    if tail {
        return_if!(!(data.max(lo)..=hi).contains(&next), -EINVAL);
        if delta > 0 {
            return_if!(end == 0, -EINVAL);
            unsafe { (end as Data).write_bytes(0, delta as usize) };
        }
    } else {
        // A head before buffer_start relocates the whole packet there. Keep the
        // Ethernet header and the entire source and destination inside the buffer.
        return_if!(!(lo..=end).contains(&data) || end > hi, -EINVAL);
        return_if!(end.saturating_sub(next) < 14, -EINVAL);
        if next < lo {
            unsafe { copy(data as Key, lo as Data, (end - data) as usize) };
        }
    }
    let field = p.cast::<u64>().wrapping_add(tail as usize);
    unsafe { field.write_unaligned(next.max(lo)) };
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

#[cold]
pub(crate) fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}

#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    // Only legacy backends signal an error via -1 and host errno.
    let rc = unsafe { apply(map_fd(map), op, k as _, v as _, flags, false) };
    return_if!(rc != -1, rc.min(0) as u64);
    let error = host_errno() as i64;
    return_if!(error == 0, -EINVAL as u64);
    -error as u64
}

vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) =>
    (unsafe { lookup(map_fd(m), k as Key, false) }) as u64);
vm_helper!(pub(crate) map_lookup_percpu_elem(m, k, c, _, _) => {
    let fd = map_fd(m);
    let slab = some_or_return!(unsafe { map_slab(fd) }, 0);
    return_if!(c >= u64::from(slab.plan.ncpu), 0);
    unsafe { slab.lookup(fd, k as Key, c as i32, &mut 0) as u64 }
});
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => unsafe { map_op(1, m, k, v, f) });
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => unsafe { map_op(2, m, k, 0, 0) });
vm_helper!(pub(crate) map_push_elem(m, v, f, _, _) => unsafe { map_op(5, m, v, v, f) });
vm_helper!(pub(crate) map_pop_elem(m, v, _, _, _) => unsafe { map_op(7, m, v, v, 0) });
vm_helper!(pub(crate) map_peek_elem(m, v, _, _, _) => unsafe { map_op(6, m, v, v, 0) });

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
vm_helper!(pub bpf_perf_event_output(_, m, _, d, sz) => {
    let fd = map_fd(m);
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let (data, size) = (d as Key, sz as usize);
    // The BPF helper exposes only success or -1, even for detailed runtime errors.
    let result = |rc: i32| u64::from(rc < 0).wrapping_neg();
    let slab = some_or_return!(unsafe { map_slab(fd) }, u64::MAX);
    #[cfg(target_os = "linux")]
    if slab.plan.ty == 1004 {
        let hooks = some_or_return!(kernel(), u64::MAX);
        return result(unsafe { (hooks.output)(slab.data().cast(), data, size) } as i32);
    }
    let slots = some_or_return!(slab.descriptors(map::dispatch::PERF_EVENT_ARRAY), u64::MAX);
    let cpu = bpftime_get_perf_output_cpu() as usize;
    let event = some_or_return!(slots.get(cpu), u64::MAX).load(Acquire);
    result(unsafe { bpftime_perf_event_output(event, data, size) })
});

vm_helper!(pub(crate) ringbuf_output(rb, data, size, flags, _) => {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let Ok(buf) = (unsafe { ring_reserve(map_fd(rb), size) }) else { return u64::MAX };
    unsafe {
        copy_padded(buf, size as usize, data as Key, size as usize);
        publish_record(buf.sub(HEADER).cast(), 0);
    }
    0
});
vm_helper!(pub(crate) ringbuf_reserve(rb, size, _, _, _) =>
    unsafe { ring_reserve(map_fd(rb), size) }.unwrap_or(null_mut()) as u64);

// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    let header = data.wrapping_sub(HEADER as u64);
    return_if!(!header.is_multiple_of(8), INVALID as u64);
    return_if!(!segment::bounds(header, HEADER as u64), INVALID as u64);
    unsafe { bpftime_ringbuf_submit(word(header, 1), data as Data, discard) };
    0
}

vm_helper!(pub(crate) ringbuf_submit(data, _, _, _, _) => unsafe { commit(data, 0) });
vm_helper!(pub(crate) ringbuf_discard(data, _, _, _, _) => unsafe { commit(data, 1) });
vm_helper!(pub(crate) ringbuf_query(rb, flags, _, _, _) => {
    let r = ring_view(map_fd(rb));
    return_if!(r.data.is_null(), 0);
    unsafe { shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags) }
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
    return_if!(vcpu < 0, (t.cpu.get(), t.leased.get()));
    (t.cpu.replace(vcpu), t.leased.replace(false))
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

vm_helper!(pub(crate) __ebpf_call_find_ufunc_id(name, _, _, _, _) => {
    return_if!(name == 0, u64::MAX);
    ufunc::find(|i| unsafe { word(name, i) })
});

vm_helper!(pub(crate) __ebpf_call_ufunc_dispatcher(id, args, _, _, _) => {
    let slot = some_or_return!(ufunc::SLOTS.get(id as usize), u64::MAX);
    let p = slot.func.load(Acquire);
    return_if!(p.is_null(), 0);
    let mask = slot.mask.load(Relaxed);
    return_if!(mask == 255 || (args == 0 && mask & 31 != 0), u64::MAX);

    // Trusted BPF argument words and the registered five-register C ABI.
    let [a, b, c, d, e] = core::array::from_fn(|i| {
        return_if!(mask & (1 << i) == 0, null_mut());
        unsafe { word::<u64>(args, i) as Ptr }
    });
    let result = unsafe { core::mem::transmute::<Ptr, Callback>(p)(a, b, c, d, e) };
    return_if!(mask & 32 == 0, 0);
    result as u64
});
