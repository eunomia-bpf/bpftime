// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Probe memory transfers, synthetic stubs, formatting output, and stack helpers.
use super::adapters::{vm_helper, words};
use super::{algorithms::*, valid_buffer};
use crate::*;
use core::{ptr::copy, sync::atomic::Ordering::Relaxed};
use map::{dispatch::STACK_TRACE, fill_stack_trace, Data, Key};
use sys::{os::probe_copy, platform, ShmSlice, EFAULT, EINVAL};

pub(crate) use sys::task::with_window;

// Safe because `win` is an exclusive `&mut ProbeWindow` and `transfer` validates `dst`.
// Keep the syscall and its iovecs off the stack on hits.
#[cfg(target_os = "linux")]
#[inline(never)]
fn refill(dst: usize, len: usize, behind: usize, fetch: usize) -> i64 {
    sys::task::thread_state()
        .and_then(|state| {
            state.with_window_mut(|win| {
                // Land the requested bytes through the kernel so a bad destination
                // fails the fill. Complete the snapshot only after that succeeded.
                let (base, end) = (win.storage.as_mut_ptr() as usize, behind + len);
                let local = [[base, behind], [dst, len], [base + end, fetch - end]];
                let got =
                    unsafe { sys::os::transfer(local_pid(), &local, [win.base, fetch], false) };
                return_if!(got < end || got > fetch, -EFAULT);
                unsafe { copy(dst as Key, (base + behind) as Data, len) };
                win.len = got;
                0
            })
        })
        .unwrap_or(-EFAULT)
}

pub use sys::os::probe_read_into as copy_into;

/// Read `len` bytes from task `pid` at `src` into `dst`, zeroing `dst` via checked writes on fault.
/// # Safety
/// `dst` must point to writable memory for `len` bytes that does not alias live Rust references.
pub unsafe fn probe_read_task(pid: i32, dst: usize, src: usize, len: usize) -> i64 {
    return_if!(unsafe { probe_copy(pid, dst, src, len, false) } == 0, 0);
    unsafe { clear_fault(dst, len, true) }
}

// Unchecked transfers require live spans and may overlap.
unsafe fn transfer(pid: i32, dst: usize, src: usize, n: usize, chk: bool, wr: bool) -> i64 {
    return_if!(chk || pid != 0, unsafe { probe_copy(pid, dst, src, n, wr) });
    (unsafe { copy(src as Key, dst as Data, n) }, 0).1
}

// A failed read may also mean the destination is inaccessible.
unsafe fn clear_fault(dst: usize, size: usize, chk: bool) -> i64 {
    let (zero, cap) = (ZERO_STACK.as_ptr() as usize, sys::task::SIZE);
    let put = |off| unsafe { transfer(0, dst + off, zero, cap.min(size - off), chk, true) == 0 };
    (0..size).step_by(cap).all(put);
    -EFAULT
}

// Copy an unchecked local NUL-terminated prefix into a verified BPF buffer.
unsafe fn copy_str(dst: Data, src: Key, cap: usize) -> i64 {
    let iter = unsafe { words::<u8>(src, cap) };
    let len = iter.take_while(|&byte| byte != 0).count();
    unsafe { copy_padded(dst, len + 1, src, len) };
    len as i64 + 1
}

// Zero-fill any unused output, including the terminator of a command name.
pub(super) unsafe fn copy_padded(dst: Data, size: usize, src: Key, len: usize) {
    (len != 0 && !core::ptr::eq(src, dst)).then(|| unsafe { copy(src, dst, len) });
    (len < size).then(|| unsafe { dst.add(len).write_bytes(0, size - len) });
}

// Outside a program or event, checked probes still have to validate an
// arbitrary native destination. In a callback the destination is a BPF
// stack/map buffer, as on a regular event-window hit.
fn check_destination() -> bool {
    CHECKED_READ && platform::tls().is_none_or(|cpu| cpu.entry.get().0 == 0) && !sys::task::active()
}

fn synthetic(src: usize) -> bool {
    sys::task::SUPPORTED && src >= 0xffff_0000_0000_0000
}

const READ_ENV: Option<&str> = option_env!("BPFTIME_CHECK_READ");
const CHECKED_READ: bool = !matches!(READ_ENV, Some(raw) if matches!(raw.as_bytes(), [b'0']));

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

enum Plan {
    Copy(i32, usize, bool),
    #[cfg(target_os = "linux")]
    Refill(usize, usize),
}
// Stack walks repeatedly read adjacent words. Only the current outer
// callback (including nested tail calls) may reuse this snapshot. Stores
// outside probe_write_user need not be visible until the next event.
fn probe_plan(dst: usize, len: usize, src: usize, stub: &mut [u8]) -> Result<Plan, i64> {
    return_if!(len == 0, Err(0));
    let ok = valid_buffer(src as u64, len as u64) && valid_buffer(dst as u64, len as u64);
    return_if!(!ok, Err(-EFAULT));
    let copy = |pid, addr, chk| Ok(Plan::Copy(pid, addr, chk));
    if synthetic(src) {
        let out = some_or_return!(stub.get_mut(..len), Err(-EFAULT));
        let bad = dst < 4096 || synthetic(dst) || !read_stub(out, src);
        return_if!(bad, Err(-EFAULT));
        return Ok(Plan::Copy(0, stub.as_ptr() as usize, check_destination()));
    }
    let thr = some_or_return!(sys::task::thread_state(), copy(0, src, CHECKED_READ));
    return_if!(!thr.iter.get().is_null(), copy(0, src, true));
    #[cfg(target_os = "linux")]
    {
        // A replay's task and stack remain local even for a remote PID.
        let has = |base, size| helper::contains(base, size, src, len);
        let local = shm::session::in_task_buf(src, len)
            || has(ZERO_STACK.as_ptr() as usize, sys::task::SIZE);
        return_if!(local, copy(0, src, check_destination()));
        let sample = thr.with_sample(|ev| (ev.pid, ev.stack_data, ev.stack_rsp, ev.stack_len));
        if let Some((pid, data, rsp, size)) = sample.filter(|ev| ev.0 > 0) {
            let addr = (!data.is_null() && has(rsp, size)).then(|| data as usize + (src - rsp));
            let hit = addr.map_or(Plan::Copy(pid, src, true), |ptr| {
                Plan::Copy(0, ptr, CHECKED_READ)
            });
            return Ok(hit);
        }
        if CHECKED_READ {
            let win_bytes = with_config(|cfg| cfg.probe_read_window_bytes as usize);
            let lookbehind = with_config(|cfg| cfg.probe_read_lookbehind_bytes as usize);
            if let Some(plan) = thr.with_window_mut(|win| {
                let bytes = win.storage.len().min(win_bytes);
                return_if!(bytes == 0, copy(0, src, true));
                let rev = src < core::mem::replace(&mut win.prev, src);
                let hit = (win.storage.as_ptr() as usize).wrapping_add(src.wrapping_sub(win.base));
                return_if!(has(win.base, win.len), copy(0, hit, false));
                // Widen only within this 4 KiB page. Oversized and straddling
                // reads fall back to a single exact transfer.
                win.len = 0;
                let page = src & 4095;
                return_if!(len > bytes || len > 4096 - page, copy(0, src, true));
                let pre = bytes.min(lookbehind);
                let bias = if rev && pre != 0 { bytes - pre } else { pre };
                let behind = bias.min(page).min(bytes - len);
                let fetch = bytes.min(4096 - page + behind);
                win.base = src - behind;
                Ok(Plan::Refill(behind, fetch))
            }) {
                return plan;
            }
        }
    }
    Ok(Plan::Copy(0, src, CHECKED_READ))
}

pub unsafe fn probe(dst: usize, len: usize, src: usize) -> i64 {
    let mut stub = [0u8; STUB_SIZE];
    match status!(probe_plan(dst, len, src, &mut stub)) {
        Plan::Copy(pid, addr, chk) => unsafe { transfer(pid, dst, addr, len, chk, false) },
        #[cfg(target_os = "linux")]
        Plan::Refill(behind, fetch) => refill(dst, len, behind, fetch),
    }
}

pub fn probe_read_words(addr: u64, out: &mut [u64]) -> bool {
    CHECKED_READ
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
    let thr = some_or_return!(sys::task::thread_state(), -sys::EPERM);
    return_if!(!thr.sample.get().is_null() || !thr.iter.get().is_null(), -sys::EPERM);
    thr.with_window_mut(|win| win.len = 0);
    return_if!(n == 0, 0);
    let invalid = |addr| !valid_buffer(addr as u64, n as u64) || synthetic(addr);
    return_if!(invalid(dst) || invalid(src), -EFAULT);
    let bytes = n as usize;
    let bad = overlaps(dst, bytes, &sys::task::THREADS)
        || overlaps(dst, bytes, &PROCESS)
        || overlaps(dst, bytes, &shm::session::TASK_BUFS);
    return_if!(bad, -EFAULT);
    let checked = !matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0"));
    unsafe { transfer(0, dst, src, bytes, checked, true) }
});

fn scan_string(
    (dst, size, src, trace): (usize, usize, usize, bool),
    mut write: impl FnMut(usize, &[u8], bool) -> i64,
) -> Result<i64, Option<bool>> {
    return_if!(size == 0, Ok(0));
    let stub = synthetic(src);
    // Exact trace reads and synthetic strings need no replay context.
    let ordinary = !trace && !stub;
    let thr = ordinary.then(sys::task::thread_state).flatten();
    let iter = thr.is_some_and(|st| !st.iter.get().is_null());
    let sample_pid = thr.and_then(|st| st.with_sample(|ev| ev.pid));
    let checked = (!trace && stub && check_destination()) || (ordinary && (iter || CHECKED_READ));
    if ordinary && !checked && sample_pid.is_none_or(|p| p <= 0) {
        return_if!(dst == 0 || src == 0, Ok(-EINVAL));
        // Unchecked local strings may overlap. Stop at NUL without reading the last byte.
        return Err(None);
    }
    // A callback or replay uses the same translation and window as a fixed-size read.
    let bad = dst < 4096 || synthetic(dst) || !valid_buffer(dst as u64, size as u64);
    return_if!(bad, Ok(-EFAULT));
    // Check for NUL before crossing even the shortest synthetic window.
    let exact = !ordinary || iter || sample_pid.is_none() && !sys::task::active();
    let page = if stub { STUB_SIZE } else { 4096 };
    let (mut scratch, mut copied) = ([0u8; 256], 0);
    loop {
        // Never touch the next page before checking this one for NUL.
        let addr = some_or_return!(src.checked_add(copied), Err(Some(checked)));
        let n = (size - copied).min(scratch.len()).min(page - addr % page);
        let chunk = some_or_return!(scratch.get_mut(..n), Ok(-EFAULT));
        let ok = match (stub, exact) {
            (true, _) => read_stub(chunk, addr),
            (_, true) => copy_into(chunk, addr) == 0,
            _ => unsafe { probe(chunk.as_mut_ptr() as usize, n, addr) == 0 },
        };
        return_if!(!ok, Err(Some(checked)));
        (n == size - copied).then(|| chunk.last_mut().map(|b| *b = 0));
        let nul = chunk.iter().position(|&b| b == 0);
        let len = nul.map_or(n, |i| i + 1);
        let rc = write(copied, chunk.get(..len).unwrap_or_default(), checked);
        return_if!(rc != 0, Ok(rc));
        copied += len;
        return_if!(nul.is_some(), Ok(copied as i64));
    }
}

vm_helper!(pub bpf_probe_read_str(dst: usize, size: usize, src: u64, _: u64, _: u64) -> i64 => {
    let put = |off, buf: &[u8], chk| {
        unsafe { transfer(0, dst + off, buf.as_ptr() as usize, buf.len(), chk, true) }
    };
    scan_string((dst, size, src as usize, false), put).unwrap_or_else(|err| match err {
        Some(chk) => unsafe { clear_fault(dst, size, chk) },
        None => unsafe { copy_str(dst as Data, src as Key, size - 1) },
    })
});

// BPF supplies readable format/argument storage and a writable destination.
// Never borrow potentially shared, unaligned argument words as a Rust slice.
pub fn valid_args(len: u64) -> bool {
    len <= 96 && len.is_multiple_of(8)
}

fn format_buf(
    dst: ShmSlice<'_>,
    (fmt, data, len, trace): (u64, u64, u64, bool),
    fb: impl ExactSizeIterator<Item = u8> + Clone,
    args: impl ExactSizeIterator<Item = u64> + Clone,
    mut raw_str: impl FnMut(u64, &mut [u8]) -> i64,
) -> i64 {
    let mut buf = [0u8; 1024];
    let (addr, size) = (dst.ptr() as u64, dst.0.len() as u64);
    // Finish reading all inputs before touching a possibly overlapping destination.
    // Only oversized, non-aliasing output needs a second pass.
    let (cap, limit) = ((size as usize).saturating_sub(1), fb.len() as u64);
    let aliases = |p, n| size != 0 && n != 0 && intersects(addr, size, p, n);
    let mut direct = false;
    loop {
        let (mut used, mut alias, mut bytes) = (0usize, aliases(data, len), fb.clone());
        let string = |arg: u64, b: &mut [u8]| {
            let spec = (b.as_mut_ptr() as usize, b.len(), arg as usize, trace);
            let put =
                |o, s: &[u8], _| (b.get_mut(o..o + s.len()).map(|d| d.copy_from_slice(s)), 0).1;
            let res = scan_string(spec, put);
            let n = res.unwrap_or_else(|e| e.map_or_else(|| raw_str(arg, b), |_| 0));
            alias |= n > 0 && aliases(arg, n as u64);
            (n - 1).max(0) as usize
        };
        let (avail, a) = (if direct { cap } else { buf.len() }, args.clone());
        let emit = |b, n: usize| {
            let k = n.min(avail.saturating_sub(used));
            if direct {
                let slice = dst.range(used, k).0;
                slice.iter().for_each(|cell| cell.store(b, Relaxed));
            } else if let Some(s) = buf.get_mut(used..used + k) {
                s.fill(b);
            }
            used = used.saturating_add(n);
        };
        status!(helper::render(&mut bytes, a, trace, string, emit));
        if trace {
            return_if!(used > logger::MAX, -sys::ENOSPC);
            with_log_ring(|r| _ = r.push(-1, buf.get(..used).unwrap_or_default()));
            return used as i64;
        }
        let n = used.min(cap);
        if !direct && n > buf.len() {
            return_if!(alias || aliases(fmt, limit - bytes.len() as u64), -EINVAL);
            direct = true;
            continue;
        }
        (!direct).then(|| dst.store(buf.get(..n).unwrap_or_default()));
        dst.range(n, 1).clear();
        return used as i64 + 1;
    }
}

fn format_limit(dst: u64, size: u64, fmt: u64, data: u64, len: u64, trace: bool) -> Option<usize> {
    let cap = size.min(1024);
    let lim = if trace { cap } else { isize::MAX as u64 };
    let ok = valid_buffer(fmt, lim) && valid_args(len) && valid_buffer(data, len);
    (ok && (trace || valid_buffer(dst, size))).then_some(lim as usize)
}

// Only invoked from unsafe BPF formatting helpers with verified register spans.
unsafe fn format_output(dst: u64, size: u64, fmt: u64, data: u64, len: u64, trace: bool) -> i64 {
    let lim = some_or_return!(format_limit(dst, size, fmt, data, len, trace), -EINVAL);
    let out = (!trace && size != 0).then(|| unsafe { ShmSlice::new(dst as Key, size as usize) });
    let (fb, arg) = unsafe { (words(fmt as Key, lim), words(data as Key, len as usize / 8)) };
    let raw =
        |addr, buf: &mut [u8]| unsafe { copy_str(buf.as_mut_ptr(), addr as Key, buf.len() - 1) };
    let dst_sl = out.unwrap_or_default();
    format_buf(dst_sl, (fmt, data, len, trace), fb, arg, raw)
}

vm_helper!(pub trace_printk(fmt, sz, a, b, c) => unsafe { format_output(0, sz, fmt, [a, b, c].as_ptr() as u64, 24, true) } as u64);
vm_helper!(pub(crate) trace_vprintk(fmt: u64, sz: u64, data: u64, len: u64) -> u64 => unsafe { format_output(0, sz, fmt, data, len, true) } as u64);
vm_helper!(pub snprintf(dst, sz, fmt, data, len) => unsafe { format_output(dst, sz, fmt, data, len, false) } as u64);

pub extern "C" fn get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut buf = [0; 127];
    let count = walk_stack(&mut buf);
    return_if!(count < 0, count as i64);
    let skip = (flags as usize & 255).min(count as usize);
    let frames = some_or_return!(buf.get(skip..count as usize), -EINVAL);
    let fill = |s: sys::View<'_, Slab>| {
        (s.plan.ty == STACK_TRACE).then(|| fill_stack_trace(&s, frames, flags))
    };
    map::with_slab(map_fd(map), fill)
        .flatten()
        .unwrap_or(-EINVAL)
}

vm_helper!(pub bpftime_get_stack(_: u64, addr: u64, size: usize, flags: u64, _: u64) -> i64 => {
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(addr, size as u64), -EFAULT);
    let mut buf = [0; 127];
    let (src, len, ret) = if !size.is_multiple_of(8) { (Key::default(), 0, -EINVAL) } else {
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
            if CHECKED_READ {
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
