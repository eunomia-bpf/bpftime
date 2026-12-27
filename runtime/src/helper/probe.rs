// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Probe memory transfers, synthetic stubs, formatting output, and stack helpers.
use super::adapters::{vm_helper, words};
use super::{algorithms::*, valid_buffer};
use crate::*;
use core::ptr::copy;
use map::{stack_trace, Data, Key};
use sys::{os::probe_copy, platform, task::ProbeWindow, EFAULT, EINVAL};

// One snapshot per outer event, shared by nested tail calls. The backing
// bytes live only for this call instead of reserving 512 bytes in every slot.
pub(crate) fn with_window<T>(run: impl FnOnce() -> T) -> T {
    let t = tls();
    return_if!(t.is_null(), run());
    // An empty span has no previous read and no initialized prefix.
    let mut window = ProbeWindow::default();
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
    let got = unsafe { sys::os::transfer(local_pid(), &local, [w.base, fetch], false) };
    return_if!(got < end || got > fetch, -EFAULT);
    let cached = w.storage.as_mut_ptr().wrapping_add(behind);
    unsafe { cached.copy_from_nonoverlapping(dst as Key, size) };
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

pub(super) unsafe fn copy_string(dst: Data, src: Key, size: usize, pad: bool) -> usize {
    let occupied = |&i: &usize| !src.is_null() && unsafe { *src.add(i) } != 0;
    let n = (0..size - 1).take_while(occupied).count();
    unsafe { copy_padded(dst, if pad { size } else { n + 1 }, src, n) };
    n + 1
}

// Zero-fill any unused output, including the terminator of a command name.
pub(super) unsafe fn copy_padded(dst: Data, size: usize, src: Key, len: usize) {
    if len != 0 && !core::ptr::eq(src, dst) {
        unsafe { copy(src, dst, len) };
    }
    if len < size {
        unsafe { dst.add(len).write_bytes(0, size - len) };
    }
}

// Outside a program or event, checked probes still have to validate an
// arbitrary native destination. In a callback the destination is a BPF
// stack/map buffer, as on a regular event-window hit.
fn check_destination() -> bool {
    checked_read() && platform::tls().is_none_or(|t| t.entry.get().0 == 0) && !sys::task::active()
}

fn synthetic(src: usize) -> bool {
    sys::task::SUPPORTED && src >= 0xffff_0000_0000_0000
}

fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}

fn read_stub(out: &mut [u8], src: usize) -> bool {
    let off = src % STUB_SIZE;
    let insn: u64 = match src - off {
        // mov %rsi, disp32(%rdi)
        FSBASE => 0xb78948 | ((crate::btf::FSBASE as u64) << 24),
        // ldr x0, [x0, #imm12 * 8]
        TLS_SET => 0xf940_0000 | ((crate::btf::TP_VALUE as u64 / 8) << 10),
        _ => return false,
    };
    let mut stub = [0u8; STUB_SIZE];
    stub[..8].copy_from_slice(&insn.to_le_bytes());
    let bytes = some_or_return!(stub.get(off..off.saturating_add(out.len())), false);
    out.copy_from_slice(bytes);
    true
}

pub unsafe fn probe(dst: usize, n: usize, src: usize) -> i64 {
    return_if!(n == 0, 0);
    let valid = |p: usize| valid_buffer(p as u64, n as u64);
    return_if!(!valid(src) || !valid(dst), -EFAULT);
    let read = |addr, c| unsafe { transfer_local(dst, addr, n, c, false) };
    if synthetic(src) {
        let mut stub = [0u8; STUB_SIZE];
        return_if!(dst < 4096 || synthetic(dst), -EFAULT);
        let out = some_or_return!(stub.get_mut(..n), -EFAULT);
        return_if!(!read_stub(out, src), -EFAULT);
        return read(stub.as_ptr() as usize, check_destination());
    }
    let checked = checked_read();
    let t = some_or_return!(unsafe { tls().as_ref() }, read(src, checked));
    return_if!(!t.iter.is_null(), read(src, true));
    #[cfg(target_os = "linux")]
    {
        // A replay's task and stack remain local even for a remote PID.
        let has = |b, l| helper::contains(b, l, src, n);
        let local = has(&raw const t.task as usize, size_of::<TaskStruct>())
            || has(ZERO_STACK.as_ptr() as usize, sys::task::SIZE);
        return_if!(local, read(src, check_destination()));
        if let Some(s) = unsafe { t.sample.as_ref() }.filter(|s| s.pid > 0) {
            let ok = !s.stack_data.is_null() && has(s.stack_rsp, s.stack_len);
            return_if!(!ok, unsafe { probe_copy(s.pid, dst, src, n, false) });
            return read(s.stack_data as usize + (src - s.stack_rsp), checked);
        }
        if let Some(w) = unsafe { t.window.as_mut() }.filter(|_| checked) {
            return unsafe { probe_window(w, dst, src, n) };
        }
    }
    read(src, checked)
}

pub fn probe_read_words(addr: u64, out: &mut [u64]) -> bool {
    checked_read()
        && unsafe { probe(out.as_mut_ptr() as usize, size_of_val(out), addr as usize) } == 0
}

vm_helper!(pub(crate) probe_read(d, n, s, _, _) => unsafe { probe(d as _, n as _, s as _) } as u64);

pub(crate) fn overlaps<T>(dst: usize, len: usize, table: &T) -> bool {
    let start = core::ptr::from_ref(table) as u64;
    intersects(dst as u64, len as u64, start, size_of::<T>() as u64)
}

fn intersects(a: u64, len: u64, b: u64, size: u64) -> bool {
    a < b.saturating_add(size) && b < a.saturating_add(len)
}

vm_helper!(pub(crate) probe_write_user(dst: usize, src: usize, n: isize, _: u64, _: u64) -> i64 => {
    let t = some_or_return!(unsafe { tls().as_ref() }, -sys::EPERM);
    return_if!(!t.sample.is_null() || !t.iter.is_null(), -sys::EPERM);
    if let Some(w) = unsafe { t.window.as_mut() } { w.len = 0; }
    return_if!(n == 0, 0);
    let invalid = |p| !valid_buffer(p as u64, n as u64) || synthetic(p);
    return_if!(invalid(dst) || invalid(src), -EFAULT);
    let n = n as usize;
    return_if!(overlaps(dst, n, &sys::task::THREADS) || overlaps(dst, n, &PROCESS), -EFAULT);
    let checked = !matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0"));
    unsafe { transfer_local(dst, src, n, checked, true) }
});

unsafe fn probe_string(dst: usize, size: usize, src: usize, trace: bool) -> i64 {
    return_if!(size == 0, 0);
    let stub = synthetic(src);
    // Exact trace reads and synthetic strings need no replay context.
    let ordinary = !trace && !stub;
    let t = ordinary.then(tls).and_then(|p| unsafe { p.as_ref() });
    let iter = t.is_some_and(|t| !t.iter.is_null());
    let sample = t.and_then(|t| unsafe { t.sample.as_ref() });
    let checked = match (trace, stub) {
        (true, _) => false,
        (_, true) => check_destination(),
        _ => iter || checked_read(),
    };
    if ordinary && !checked && sample.is_none_or(|s| s.pid <= 0) {
        return_if!(dst == 0 || src == 0, -EINVAL);
        // Unchecked local strings may overlap. Stop at NUL without reading the last byte.
        return unsafe { copy_string(dst as Data, src as Key, size, false) } as i64;
    }
    // A callback or replay uses the same translation and window as a fixed-size read.
    return_if!(dst < 4096 || synthetic(dst), -EFAULT);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    // Check for NUL before crossing even the shortest synthetic window.
    let exact = !ordinary || iter || sample.is_none() && !sys::task::active();
    let page = if stub { STUB_SIZE } else { 4096 };
    let mut scratch = [0u8; 256];
    let mut copied = 0;
    let fault = || unsafe { clear_fault(dst, size, checked) };
    loop {
        // Never touch the next page before checking this one for NUL.
        let addr = some_or_return!(src.checked_add(copied), fault());
        let n = (size - copied).min(scratch.len()).min(page - addr % page);
        let chunk = some_or_return!(scratch.get_mut(..n), -EFAULT);
        let p = chunk.as_mut_ptr() as usize;
        let ok = match (stub, exact) {
            (true, _) => read_stub(chunk, addr),
            (_, true) => unsafe { probe_copy(0, p, addr, n, false) == 0 },
            _ => unsafe { probe(p, n, addr) == 0 },
        };
        return_if!(!ok, fault());
        if n == size - copied {
            *some_or_return!(chunk.last_mut(), -EFAULT) = 0;
        }
        let nul = chunk.iter().position(|&b| b == 0);
        let len = nul.map_or(n, |i| i + 1);
        let rc = unsafe { transfer_local(dst + copied, p, len, checked, true) };
        return_if!(rc != 0, rc);
        copied += len;
        return_if!(nul.is_some(), copied as i64);
    }
}

vm_helper!(pub bpf_probe_read_str(d: usize, n: usize, s: u64, _: u64, _: u64) -> i64 => unsafe { probe_string(d, n, s as _, false) });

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
    let aliases = |p, n| size != 0 && n != 0 && intersects(dst, size, p, n);
    let mut direct = false;
    loop {
        let mut used = 0usize;
        let mut alias = aliases(data, len);
        let mut bytes = unsafe { words(fmt as Key, limit as usize) };
        let args = unsafe { words(data as Key, len as usize / 8) };
        let string = |arg: u64, b: &mut [u8]| {
            let n = unsafe { probe_string(b.as_mut_ptr() as usize, b.len(), arg as usize, trace) };
            alias |= n > 0 && aliases(arg, n as u64);
            (n - 1).max(0) as usize
        };
        let available = if direct { cap } else { buf.len() };
        status!(helper::render(&mut bytes, args, trace, string, |b, n| {
            if n != 0 && used < available {
                let count = n.min(available - used);
                if direct {
                    unsafe { (dst as Data).add(used).write_bytes(b, count) };
                } else if let Some(s) = buf.get_mut(used..used + count) {
                    s.fill(b);
                }
            }
            used = used.saturating_add(n);
        }));
        if trace {
            return_if!(used > logger::MAX, -sys::ENOSPC);
            unsafe { log_emit(-1, buf.get(..used).unwrap_or_default()) };
            return used as i64;
        }
        let n = used.min(cap);
        if !direct && n > buf.len() {
            return_if!(alias || aliases(fmt, limit - bytes.len() as u64), -EINVAL);
            direct = true;
            continue;
        }
        if size != 0 {
            let src = if direct { dst as Key } else { buf.as_ptr() };
            unsafe { copy_padded(dst as Data, n + 1, src, n) };
        }
        return used as i64 + 1;
    }
}

vm_helper!(pub trace_printk(fmt, sz, a, b, c) => unsafe { format_output(0, sz, fmt, [a, b, c].as_ptr() as u64, 24, true) } as u64);
vm_helper!(pub(crate) trace_vprintk(fmt: u64, sz: u64, data: u64, len: u64) -> u64 => unsafe { format_output(0, sz, fmt, data, len, true) } as u64);
vm_helper!(pub(crate) snprintf(dst, sz, fmt, data, len) => unsafe { format_output(dst, sz, fmt, data, len, false) } as u64);

vm_helper!(pub get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 => {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut buf = [0; 127];
    let n = walk_stack(&mut buf);
    return_if!(n < 0, n as i64);
    let skip = (flags as usize & 255).min(n as usize);
    let frames = some_or_return!(buf.get(skip..n as usize), -EINVAL);
    let h = some_or_return!(unsafe { stack_map(map_fd(map)) }, -EINVAL);
    stack_trace::fill(&h, frames, flags)
});

vm_helper!(pub bpftime_get_stack(_: u64, addr: u64, size: usize, flags: u64, _: u64) -> i64 => {
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(addr, size as u64), -EFAULT);
    let mut buf = [0; 127];
    let (src, len, ret) = if !size.is_multiple_of(8) { (core::ptr::null(), 0, -EINVAL) } else {
        let n = walk_stack(&mut buf);
        return_if!(n < 0, n as i64);
        let skip = flags as usize & 255;
        let len = size.min((n as usize).saturating_sub(skip) * 8);
        let ret = if n > 0 && skip > n as usize { -EFAULT } else { len as i64 };
        (buf.as_ptr().wrapping_add(skip).cast(), len, ret)
    };
    unsafe { copy_padded(addr as Data, size, src, len) };
    ret
});

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod synthetic_tests {
    use super::*;

    #[test]
    fn stub_reads_are_bounded_and_leave_errno_unchanged() {
        unsafe {
            let off = crate::btf::FSBASE as u32;
            let err = sys::errno_slot();
            let before = err.get();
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
            assert_eq!(err.get(), before);
        }
    }
}
