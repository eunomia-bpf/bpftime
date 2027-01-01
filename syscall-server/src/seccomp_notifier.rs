// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! USER_NOTIF workers and native-ABI classic BPF filter.
use super::*;
use bpftime_vm::Insn;
use context::hooks::dispatch;
use core::sync::atomic::Ordering::*;

pub(super) const STARTING: u32 = 2;
const NEW_LISTENER: i64 = 8;
const TSYNC_ESRCH: i64 = 1 | 16;
const CONTINUE: u32 = 1;
const RECV: i64 = 0xc0502100;
const SEND: i64 = 0xc0182101;
syscall_attrs! {
    Request { id: u64, pid: u32, flags: u32, nr: i32, arch: u32, ip: u64, args: [i64; 6] }
    Response { id: u64, val: i64, error: i32, flags: u32 }
    Program { len: u16, filter: u64 }
}
const _: () = assert!(size_of::<Request>() == 80 && size_of::<Response>() == 24);
#[cfg(test)]
mod tests;
#[cfg(test)]
use tests::{raw, spawn};
type Start = extern "C" fn(usize) -> usize;
#[cfg_attr(test, allow(dead_code))]
unsafe extern "C" {
    static __ehdr_start: u8;
    static etext: u8;
    fn pthread_create(tid: &mut usize, attr: usize, run: Start, arg: usize) -> i32;
    fn pthread_detach(tid: usize) -> i32;
}
fn sc(nr: i64, a0: i64, a1: i64, a2: i64) -> i64 {
    unsafe { raw(nr, a0, a1, a2, 0, 0, 0) }
}
#[cfg(not(test))]
fn spawn() -> Option<()> {
    let mut tid = 0;
    let rc = unsafe { pthread_create(&mut tid, 0, worker, 0) };
    return_if!(rc != 0, None);
    unsafe { pthread_detach(tid) };
    Some(())
}

// Keep both bounds local even when the executable exports etext.
core::arch::global_asm!(".hidden __ehdr_start", ".hidden etext");

extern "C" fn worker(_: usize) -> usize {
    let owner = i64::from(getpid());
    // Loop bounded slices until install() publishes DISABLED (1) or fd + 3.
    let mut state = STARTING;
    while state == STARTING {
        state = wait_while(&LISTENER, STARTING);
    }
    let fd = i64::from(state) - 3;
    return_if!(fd < 0, 0);
    let send = |resp: &mut Response| retry(|| sc(SYS_IOCTL, fd, SEND, from_mut(resp) as i64));
    loop {
        let mut req = Request::default();
        match sc(SYS_IOCTL, fd, RECV, from_mut(&mut req) as i64) {
            -4 | -2 => continue,
            rc if rc < 0 => return 0,
            _ => {}
        }
        // Children inherit the filter, not the parent's address space or fd table.
        let same_process = sc(SYS_TGKILL, owner, req.pid.into(), 0) == 0;
        let ordinary_wait = matches!(i64::from(req.nr), SYS_EPOLL_WAIT | SYS_EPOLL_PWAIT)
            && local_epoll::owner(req.args[0] as i32).is_none();
        let mut resp = Response::default();
        (resp.id, resp.flags) = (req.id, u32::from(!same_process || ordinary_wait));
        let serve = || match unsafe { dispatch(req.nr.into(), req.args, req.pid) } {
            rc @ -4095..=-1 => (0, rc as i32),
            rc => (rc, 0),
        };
        if same_process && !ordinary_wait {
            (resp.val, resp.error) = serve();
        }
        let mut rc = send(&mut resp);
        // Pre-5.5 kernels reject CONTINUE. Always answer the caller.
        if rc == -22 && resp.flags == CONTINUE {
            (resp.flags, resp.error) = (0, -38);
            if same_process && ordinary_wait {
                (resp.val, resp.error) = serve();
            }
            rc = send(&mut resp);
        }
        if !matches!(rc, 0 | -2) {
            message(4, b"seccomp response SEND failed");
        }
    }
}

const fn load(offset: u32) -> Insn {
    Insn::classic(0x20, 0, 0, offset)
}
const fn eq(value: i64, yes: u8, no: u8) -> Insn {
    Insn::classic(0x15, yes, no, value as u32)
}
const CHECK: u8 = u8::MAX;
const NOTIFY: Insn = Insn::classic(6, 0, 0, 0x7fc00000);
const ALLOW: Insn = Insn::classic(6, 0, 0, 0x7fff0000);
const ARCH: i64 = if cfg!(target_arch = "x86_64") {
    0xc000003e
} else {
    0xc00000b7
};
// Only notification candidates need the instruction pointer check. Other
// syscalls keep the kernel's unconditional-allow fast path.
macro_rules! filter {
    ($($nr:ident),+; $($rule:tt)*) => {
        [load(4), eq(ARCH, 1, 0), ALLOW, load(0), $(eq($nr, CHECK, 0),)+ $($rule)*]
    };
}
fn listen() -> Option<i32> {
    (0..4).try_for_each(|_| spawn())?;
    let (start, end) = (&raw const __ehdr_start as u64, &raw const etext as u64);
    let mut code = filter! {
        SYS_BPF, SYS_PERF_EVENT_OPEN, SYS_OPENAT, SYS_STATFS, SYS_NEWFSTATAT, SYS_READLINKAT,
        SYS_STATX, SYS_FACCESSAT, SYS_FACCESSAT2, SYS_CLOSE, SYS_DUP, SYS_DUP3, SYS_MUNMAP,
        SYS_EPOLL_CREATE1, SYS_EPOLL_CTL, SYS_EPOLL_PWAIT;
        #[cfg(target_arch = "x86_64")] eq(SYS_DUP2, CHECK, 0),
        #[cfg(target_arch = "x86_64")] eq(SYS_EPOLL_WAIT, CHECK, 0),
        // ioctl: only the perf '$' family.
        eq(SYS_IOCTL, 0, 4), load(24), Insn::classic(0x54, 0, 0, 0xff00),
        eq(PERF_EVENT_IOC_ENABLE as i64, CHECK, 0), ALLOW,
        // mmap: anonymous mappings and fd -1 stay native.
        eq(SYS_MMAP, 0, 5), load(40), Insn::classic(0x45, 2, 0, MAP_ANONYMOUS as u32),
        load(48), eq(-1, 0, CHECK), ALLOW,
        eq(SYS_FCNTL, 0, 4), load(24), eq(F_DUPFD as i64, CHECK, 0),
        eq(F_DUPFD_CLOEXEC as i64, CHECK, 0), ALLOW,
        // Only MEMLOCK compatibility requires notification.
        eq(SYS_PRLIMIT64, 0, 3), load(24), eq(8, CHECK, 0), ALLOW,
        eq(SYS_SETRLIMIT, 0, 2), load(16), eq(8, CHECK, 0), ALLOW,
        // Server raw calls service the notification without re-entering the
        // listener. Compare both halves even if the image crosses 4 GiB.
        load(12), Insn::classic(0x25, 3, 0, (start >> 32) as u32), eq((start >> 32) as i64, 0, 7),
        load(8), Insn::classic(0x35, 0, 5, start as u32),
        load(12), Insn::classic(0x25, 3, 0, (end >> 32) as u32), eq((end >> 32) as i64, 0, 3),
        load(8), Insn::classic(0x35, 0, 1, end as u32), NOTIFY, ALLOW,
    };
    // Resolve each CHECK directly to the shared IP test (no jump stubs).
    let guard = code.len() - 12;
    for (idx, rule) in code[..guard].iter_mut().enumerate() {
        let to = (guard - idx - 1) as u8;
        let map = |op| if op == CHECK { to } else { op };
        rule.off = i16::from_ne_bytes(rule.off.to_ne_bytes().map(map));
    }
    let program = Program {
        len: code.len() as u16,
        filter: code.as_ptr() as u64,
    };
    return_if!(sc(SYS_PRCTL, 38, 1, 0) < 0, None);
    let set = |flags| sc(SYS_SECCOMP, 1, flags, core::ptr::from_ref(&program) as i64);
    // TSYNC_ESRCH distinguishes a failing sibling TID from a listener fd.
    let fd = match set(NEW_LISTENER | TSYNC_ESRCH) {
        -22 | -3 => set(NEW_LISTENER), // old kernel or divergent sibling
        rc => rc,
    };
    (fd >= 0).then_some(fd as i32)
}
pub(super) fn install() -> bool {
    let fd = listen();
    LISTENER.store(fd.map_or(1, |num| num as u32 + 3), Release);
    wake(&LISTENER, true);
    fd.inspect(|_| message(2, b"Using rootless seccomp notification for Go syscalls"))
        .is_some()
}
