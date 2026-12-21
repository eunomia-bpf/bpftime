// SPDX-License-Identifier: MIT
//! USER_NOTIF workers and native-ABI classic BPF filter.
use super::*;
use core::sync::atomic::{AtomicI32, AtomicU32, Ordering::*};
use rootless_map_files::Resolution;

const TGKILL: i64 = if X86 { 234 } else { 131 };
const PERF_EVENT_OPEN: i64 = if X86 { 298 } else { 241 };
const MMAP: i64 = if X86 { 9 } else { 222 };
const MUNMAP: i64 = if X86 { 11 } else { 215 };
const DUP3: i64 = if X86 { 292 } else { 24 };
const EPOLL_CREATE1: i64 = if X86 { 291 } else { 20 };
const EPOLL_CTL: i64 = if X86 { 233 } else { 21 };
const PRLIMIT64: i64 = if X86 { 302 } else { 261 };
const SETRLIMIT: i64 = if X86 { 160 } else { 164 };
const PRCTL: i64 = if X86 { 157 } else { 167 };
const SECCOMP: i64 = if X86 { 317 } else { 277 };
const BPF: i64 = if X86 { 321 } else { 280 };
const STATFS: i64 = if X86 { 137 } else { 43 };
const ACCESS: i64 = if X86 { 269 } else { 48 };
const ACCESS2: i64 = 439;
const EPOLL_PWAIT: i64 = if X86 { 281 } else { 22 };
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
#[export_name = "bpftime_seccomp_listener"]
static LISTENER: AtomicI32 = AtomicI32::new(-1);
const UNLOCKED: u32 = 0;
const LOCKED: u32 = 1;
const CONTENDED: u32 = 2;
static DISPATCH: AtomicU32 = AtomicU32::new(UNLOCKED);
unsafe extern "C" {
    fn pthread_create(
        tid: *mut usize,
        attr: Ptr,
        entry: unsafe extern "C" fn(Ptr) -> Ptr,
        arg: Ptr,
    ) -> i32;
    fn pthread_detach(tid: usize) -> i32;
    fn bpftime_syscall_server__dispatch_raw_syscall(
        nr: i64,
        a: i64,
        b: i64,
        c: i64,
        d: i64,
        e: i64,
        f: i64,
        g: i64,
        h: i64,
        i: i64,
    ) -> i64;
}

unsafe fn redirected(nr: i64, [fd, name, c, d, e, f]: [i64; 6]) -> Option<i64> {
    if !matches!(nr, OPENAT | FSTATAT | READLINKAT | STATX | ACCESS | ACCESS2) || name == 0 {
        return None;
    }
    let path = CStr::from_ptr(name as Name);
    if nr != READLINKAT {
        let writable = nr == OPENAT && c & (3 | 0o1000 | 0o100) != 0;
        let mut out = [0; 4096];
        if utils::redirect(path, writable, &mut out).is_some() {
            return Some(raw(nr, AT_FDCWD, out.as_ptr() as i64, c, d, e, f));
        }
    }
    if matches!(nr, ACCESS | ACCESS2) {
        return None;
    }
    let link = maps::parse(path.to_bytes())?;
    let mut out = Resolution {
        logical: [0; 4096],
        accessible: [0; 4096],
    };
    if rootless_map_files::resolve(link, &mut out).is_none() {
        return Some(-1);
    }
    if nr == READLINKAT {
        let n = CStr::from_bytes_until_nul(&out.logical)
            .ok()?
            .to_bytes()
            .len()
            .min(d as usize);
        if c == 0 {
            return Some(-14);
        }
        core::ptr::copy_nonoverlapping(out.logical.as_ptr(), c as *mut u8, n);
        return Some(n as i64);
    }
    Some(raw(nr, fd, out.accessible.as_ptr() as i64, c, d, e, f))
}
unsafe fn dispatch(nr: i64, args: [i64; 6]) -> i64 {
    let [a, b, c, d, e, f] = args;
    if nr == BPF && a == 36 {
        return -22;
    }
    if nr == STATFS
        && a != 0
        && b != 0
        && matches!(
            CStr::from_ptr(a as Name).to_bytes(),
            b"/sys/kernel/tracing" | b"/sys/kernel/debug/tracing"
        )
    {
        // Linux statfs on both supported LP64 targets.
        (b as *mut [i64; 15]).write_unaligned([0; 15]);
        (b as *mut i64).write_unaligned(0x74726163);
        return 0;
    }
    if let Some(rc) = redirected(nr, args) {
        return rc;
    }
    // Never hold the dispatch lock across an epoll wait.
    let wait = nr == EPOLL_PWAIT || (X86 && nr == 232);
    if !wait
        && DISPATCH
            .compare_exchange(UNLOCKED, LOCKED, Acquire, Relaxed)
            .is_err()
    {
        // Keep CONTENDED when acquiring on the slow path so each owner
        // wakes the next sleeper, even if a new worker acquired first.
        while DISPATCH.swap(CONTENDED, Acquire) != UNLOCKED {
            wait_word(DISPATCH.as_ptr(), CONTENDED);
        }
    }
    let rc = bpftime_syscall_server__dispatch_raw_syscall(nr, a, b, c, d, e, f, 0, 0, 0);
    if !wait && DISPATCH.swap(UNLOCKED, Release) == CONTENDED {
        wake_word(DISPATCH.as_ptr(), 1);
    }
    rc
}
unsafe fn send(fd: i64, mut resp: Response) {
    loop {
        match raw(IOCTL, fd, SEND, &raw mut resp as i64, 0, 0, 0) {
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
        match raw(IOCTL, fd, RECV, &raw mut req as i64, 0, 0, 0) {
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
        if raw(TGKILL, owner as i64, req.pid.into(), 0, 0, 0, 0) != 0 {
            resp.flags = CONTINUE;
        } else {
            let result = dispatch(req.nr.into(), req.args);
            if (-4095..0).contains(&result) {
                resp.error = result as i32
            } else {
                resp.val = result
            }
        }
        send(fd, resp);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Insn {
    code: u16,
    yes: u8,
    no: u8,
    k: u32,
}
const fn insn(code: u16, k: i64, yes: u8, no: u8) -> Insn {
    Insn {
        code,
        k: k as u32,
        yes,
        no,
    }
}
const fn load(offset: i64) -> Insn {
    insn(0x20, offset, 0, 0)
}
const fn eq(value: i64, yes: u8, no: u8) -> Insn {
    insn(0x15, value, yes, no)
}
const NOTIFY: Insn = insn(6, 0x7fc00000, 0, 0);
const ALLOW: Insn = insn(6, 0x7fff0000, 0, 0);
const ARCH: i64 = if X86 { 0xc000003e } else { 0xc00000b7 };
const FILTER: &[Insn] = &[
    load(4),
    eq(ARCH, 1, 0),
    ALLOW,
    load(0),
    eq(BPF, 0, 1),
    NOTIFY,
    eq(PERF_EVENT_OPEN, 0, 1),
    NOTIFY, // perf_event_open
    eq(OPENAT, 0, 1),
    NOTIFY,
    eq(STATFS, 0, 1),
    NOTIFY,
    eq(FSTATAT, 0, 1),
    NOTIFY,
    eq(READLINKAT, 0, 1),
    NOTIFY,
    eq(STATX, 0, 1),
    NOTIFY,
    eq(ACCESS, 0, 1),
    NOTIFY,
    eq(ACCESS2, 0, 1),
    NOTIFY,
    eq(CLOSE, 0, 1),
    NOTIFY,
    // ioctl: only the perf '$' family.
    eq(IOCTL, 0, 5),
    load(24),
    insn(0x54, 0xff00, 0, 0),
    eq(0x2400, 0, 1),
    NOTIFY,
    ALLOW,
    // mmap: anonymous mappings and fd -1 stay native.
    eq(MMAP, 0, 6),
    load(40),
    insn(0x45, 0x20, 3, 0),
    load(48),
    eq(-1, 1, 0),
    NOTIFY,
    ALLOW,
    eq(MUNMAP, 0, 1),
    NOTIFY, // munmap
    eq(FCNTL, 0, 5),
    load(24),
    eq(0, 2, 0),
    eq(1030, 1, 0),
    ALLOW,
    NOTIFY,
    eq(DUP3, 0, 1),
    NOTIFY, // dup3
    eq(EPOLL_CREATE1, 0, 1),
    NOTIFY, // epoll_create1
    eq(EPOLL_CTL, 0, 1),
    NOTIFY, // epoll_ctl
    #[cfg(target_arch = "x86_64")]
    eq(232, 0, 1),
    #[cfg(target_arch = "x86_64")]
    NOTIFY,
    eq(EPOLL_PWAIT, 0, 1),
    NOTIFY,
    // Only MEMLOCK compatibility requires notification.
    eq(PRLIMIT64, 0, 4),
    load(24),
    eq(8, 0, 1),
    NOTIFY,
    ALLOW,
    eq(SETRLIMIT, 0, 4),
    load(16),
    eq(8, 0, 1),
    NOTIFY,
    ALLOW,
    ALLOW,
];
#[repr(C)]
struct Program {
    len: u16,
    filter: *const Insn,
}
unsafe fn listen() -> Option<i32> {
    let owner = getpid() as Ptr;
    for _ in 0..4 {
        let mut tid = 0;
        if pthread_create(&mut tid, null_mut(), worker, owner) != 0 {
            return None;
        }
        pthread_detach(tid);
    }
    let program = Program {
        len: FILTER.len() as u16,
        filter: FILTER.as_ptr(),
    };
    if raw(PRCTL, 38, 1, 0, 0, 0, 0) < 0 {
        return None;
    }
    let fd = raw(SECCOMP, 1, 8, &raw const program as i64, 0, 0, 0);
    (fd >= 0).then_some(fd as i32)
}
#[export_name = "bpftime_install_seccomp"]
pub(super) unsafe extern "C" fn install() -> bool {
    if getenv(c"BPFTIME_GO_SECCOMP".as_ptr()).is_null() {
        return false;
    }
    let fd = listen();
    LISTENER.store(fd.unwrap_or(-2), Release);
    wake_word(LISTENER.as_ptr().cast(), i32::MAX);
    if fd.is_some() {
        log_output::message(2, b"Using rootless seccomp notification for Go syscalls");
    }
    fd.is_some()
}
