// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! USER_NOTIF workers and native-ABI classic BPF filter.
use super::*;
#[cfg(not(all(test, native_tests)))]
use crate::context::hooks::dispatch as passthrough;
use bpftime_vm::Insn;
#[cfg(test)]
use core::sync::atomic::AtomicI32;
use core::sync::atomic::Ordering::*;
use rootless_map_files::Resolution;

const TGKILL: i64 = if X86 { 234 } else { 131 };
const PRCTL: i64 = if X86 { 157 } else { 167 };
const SECCOMP: i64 = if X86 { 317 } else { 277 };
const STATFS: i64 = if X86 { 137 } else { 43 };
const CONTINUE: u32 = 1;
const RECV: i64 = 0xc0502100;
const SEND: i64 = 0xc0182101;
#[repr(C)]
#[derive(Default)]
struct Request {
    id: u64,
    pid: u32,
    flags: u32,
    nr: i32,
    arch: u32,
    ip: u64,
    args: [i64; 6],
}
#[repr(C)]
#[derive(Default)]
struct Response {
    id: u64,
    val: i64,
    error: i32,
    flags: u32,
}
const _: () = assert!(size_of::<Request>() == 80 && size_of::<Response>() == 24);
#[cfg(all(test, native_tests))]
mod tests;
#[cfg(all(test, native_tests))]
use tests::{passthrough, pthread_create, pthread_detach, raw};
#[cfg(not(all(test, native_tests)))]
unsafe extern "C" {
    fn pthread_create(
        tid: &mut usize,
        attr: Ptr,
        entry: unsafe extern "C" fn(Ptr) -> Ptr,
        arg: Ptr,
    ) -> i32;
    fn pthread_detach(tid: usize) -> i32;
}

unsafe fn redirected(nr: i64, [fd, name, c, d, e, f]: [i64; 6]) -> Option<i64> {
    if !matches!(nr, OPENAT | FSTATAT | READLINKAT | STATX | ACCESS | ACCESS2) || name == 0 {
        return None;
    }
    let path = unsafe { CStr::from_ptr(name as Name) };
    if nr != READLINKAT {
        let writable = nr == OPENAT && utils::writable(c as i32);
        let mut out = [0; 4096];
        if utils::redirect(path, writable, &mut out).is_some() {
            return Some(unsafe { raw(nr, AT_FDCWD, out.as_ptr() as i64, c, d, e, f) });
        }
    }
    return_if!(matches!(nr, ACCESS | ACCESS2), None);
    let link = maps::parse(path.to_bytes())?;
    let mut out = Resolution::EMPTY;
    return_if!(
        rootless_map_files::resolve(link, &mut out).is_none(),
        Some(-1)
    );
    if nr == READLINKAT {
        let name = CStr::from_bytes_until_nul(&out.logical).ok()?;
        let n = name.count_bytes().min(d as usize);
        return_if!(c == 0, Some(-14));
        unsafe { core::ptr::copy_nonoverlapping(out.logical.as_ptr(), c as *mut u8, n) };
        return Some(n as i64);
    }
    Some(unsafe { raw(nr, fd, out.accessible.as_ptr() as i64, c, d, e, f) })
}
unsafe fn dispatch(nr: i64, args: [i64; 6], _tid: u32) -> i64 {
    let [a, b, c, ..] = args;
    return_if!(nr == BPF && a == 36, -22);
    if nr == STATFS
        && a != 0
        && b != 0
        && matches!(
            unsafe { CStr::from_ptr(a as Name) }.to_bytes(),
            b"/sys/kernel/tracing" | b"/sys/kernel/debug/tracing"
        )
    {
        // Linux statfs on both supported LP64 targets.
        let mut stat = [0i64; 15];
        stat[0] = 0x74726163;
        unsafe { (b as *mut [i64; 15]).write_unaligned(stat) };
        return 0;
    }
    if let Some(rc) = unsafe { redirected(nr, args) } {
        return rc;
    }
    // Like the preload entry points, workers must enter the kernel unlocked.
    #[cfg(all(feature = "context", any(not(test), native_tests)))]
    match nr {
        BPF => return unsafe { context::bpf::handle(a as i32, b as Ptr, c as usize, _tid) }.into(),
        CLOSE => return context::fd::close_local(a as i32).into(),
        DUP => return context::fd::dup_local(a as i32, None).into(),
        33 if X86 && a as i32 != b as i32 => {
            return context::fd::dup3_local(a as i32, b as i32, 0).into()
        }
        DUP3 => return context::fd::dup3_local(a as i32, b as i32, c as i32).into(),
        FCNTL => return context::fd::dup_local(a as i32, Some((b as i32, c))).into(),
        _ => {}
    }
    unsafe { passthrough(nr, args) }
}
fn send(fd: i64, mut resp: Response) {
    loop {
        match unsafe { raw(IOCTL, fd, SEND, &raw mut resp as i64, 0, 0, 0) } {
            -4 => continue,
            // Pre-5.5 kernels reject CONTINUE. Always answer the caller.
            -22 if resp.flags == CONTINUE => {
                resp.flags = 0;
                resp.error = -38;
                resp.val = 0;
            }
            0 | -2 => return,
            _ => {
                log_output::message(4, b"seccomp response SEND failed");
                return;
            }
        }
    }
}
unsafe extern "C" fn worker(owner: Ptr) -> Ptr {
    let fd = loop {
        match LISTENER.load(Acquire) {
            -2 => return null_mut(),
            -1 => wait_word(LISTENER.as_ptr().cast(), (-1i32) as u32),
            n => break i64::from(n),
        }
    };
    loop {
        let mut req = Request::default();
        match unsafe { raw(IOCTL, fd, RECV, &raw mut req as i64, 0, 0, 0) } {
            -4 | -2 => continue,
            n if n < 0 => return null_mut(),
            _ => {}
        }
        let mut resp = Response {
            id: req.id,
            ..Response::default()
        };
        // Never dereference child pointers or mutate the parent's fd table
        // on behalf of a forked process that inherited the filter.
        if unsafe { raw(TGKILL, owner as i64, req.pid.into(), 0, 0, 0, 0) } != 0 {
            resp.flags = CONTINUE;
        } else {
            let result = unsafe { dispatch(req.nr.into(), req.args, req.pid) };
            if (-4095..0).contains(&result) {
                resp.error = result as i32
            } else {
                resp.val = result
            }
        }
        send(fd, resp);
    }
}

const fn load(offset: u32) -> Insn {
    Insn::classic(0x20, 0, 0, offset)
}
const fn eq(value: i64, yes: u8, no: u8) -> Insn {
    Insn::classic(0x15, yes, no, value as u32)
}
const NOTIFY: Insn = Insn::classic(6, 0, 0, 0x7fc00000);
const ALLOW: Insn = Insn::classic(6, 0, 0, 0x7fff0000);
const ARCH: i64 = if X86 { 0xc000003e } else { 0xc00000b7 };
// Expand the unconditional prefix in place, preserving instruction order.
macro_rules! filter {
    ($($nr:ident),+; $($rule:tt)*) => {
        &[load(4), eq(ARCH, 1, 0), ALLOW, load(0),
          $(eq($nr, 0, 1), NOTIFY,)+
          $($rule)* ALLOW]
    };
}
const FILTER: &[Insn] = filter! {
    BPF, PERF_EVENT_OPEN, OPENAT, STATFS, FSTATAT, READLINKAT, STATX, ACCESS, ACCESS2,
    CLOSE, DUP, DUP3;
    #[cfg(target_arch = "x86_64")] eq(33, 0, 1), // dup2
    #[cfg(target_arch = "x86_64")] NOTIFY,
    // ioctl: only the perf '$' family.
    eq(IOCTL, 0, 5), load(24), Insn::classic(0x54, 0, 0, 0xff00), eq(0x2400, 0, 1), NOTIFY, ALLOW,
    // mmap: anonymous mappings and fd -1 stay native.
    eq(MMAP, 0, 6), load(40), Insn::classic(0x45, 3, 0, 0x20), load(48), eq(-1, 1, 0), NOTIFY, ALLOW,
    eq(MUNMAP, 0, 1), NOTIFY,
    eq(FCNTL, 0, 5), load(24), eq(0, 2, 0), eq(1030, 1, 0), ALLOW, NOTIFY,
    eq(EPOLL_CREATE1, 0, 1), NOTIFY,
    eq(EPOLL_CTL, 0, 1), NOTIFY,
    #[cfg(target_arch = "x86_64")] eq(232, 0, 1),
    #[cfg(target_arch = "x86_64")] NOTIFY,
    eq(EPOLL_PWAIT, 0, 1), NOTIFY,
    // Only MEMLOCK compatibility requires notification.
    eq(PRLIMIT64, 0, 4), load(24), eq(8, 0, 1), NOTIFY, ALLOW,
    eq(SETRLIMIT, 0, 4), load(16), eq(8, 0, 1), NOTIFY, ALLOW,
    // Only the tagged getpid probe returns zero (SECCOMP_RET_ERRNO | 0).
    eq(GETPID, 0, 5), load(16), eq(FILTER_PROBE, 0, 3),
    load(20), eq(FILTER_PROBE >> 32, 0, 1), Insn::classic(6, 0, 0, 0x50000),
};
#[repr(C)]
struct Program {
    len: u16,
    filter: *const Insn,
}
fn listen() -> Option<i32> {
    let owner = getpid() as Ptr;
    for _ in 0..4 {
        let mut tid = 0;
        unsafe {
            return_if!(
                pthread_create(&mut tid, null_mut(), worker, owner) != 0,
                None
            );
            pthread_detach(tid);
        }
    }
    let program = Program {
        len: FILTER.len() as u16,
        filter: FILTER.as_ptr(),
    };
    return_if!(unsafe { raw(PRCTL, 38, 1, 0, 0, 0, 0) } < 0, None);
    let fd = unsafe { raw(SECCOMP, 1, 8, &raw const program as i64, 0, 0, 0) };
    (fd >= 0).then_some(fd as i32)
}
pub(super) fn install() -> bool {
    return_if!(!utils::present(c"BPFTIME_GO_SECCOMP"), false);
    let fd = listen();
    LISTENER.store(fd.unwrap_or(-2), Release);
    wake_word(LISTENER.as_ptr().cast(), i32::MAX);
    if fd.is_some() {
        log_output::message(2, b"Using rootless seccomp notification for Go syscalls");
    }
    fd.is_some()
}
