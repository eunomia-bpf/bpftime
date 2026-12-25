// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! USER_NOTIF workers and native-ABI classic BPF filter.
use super::*;
use bpftime_vm::Insn;
use context::hooks::dispatch;
use core::sync::atomic::Ordering::*;

const TGKILL: i64 = if X86 { 234 } else { 131 };
const PRCTL: i64 = if X86 { 157 } else { 167 };
const SECCOMP: i64 = if X86 { 317 } else { 277 };
pub(super) const STARTING: u32 = (-3i32).cast_unsigned();
const CONTINUE: u32 = 1;
const RECV: i64 = 0xc0502100;
const SEND: i64 = 0xc0182101;
syscall_attrs! {
    Request { id: u64, pid: u32, flags: u32, nr: i32, arch: u32, ip: u64, args: [i64; 6] }
    Response { id: u64, val: i64, error: i32, flags: u32 }
    Program { len: u16, filter: *const Insn }
}
const _: () = assert!(size_of::<Request>() == 80 && size_of::<Response>() == 24);
#[cfg(test)]
mod tests;
#[cfg(test)]
use tests::{raw, spawn};
unsafe extern "C" {
    static __ehdr_start: u8;
    static etext: u8;
    #[cfg(not(test))]
    fn pthread_create(tid: &mut usize, attr: Ptr, f: extern "C" fn(Ptr) -> Ptr, arg: Ptr) -> i32;
    #[cfg(not(test))]
    fn pthread_detach(tid: usize) -> i32;
}
#[cfg(not(test))]
fn spawn() -> Option<()> {
    let mut tid = 0;
    unsafe {
        let rc = pthread_create(&mut tid, null_mut(), worker, null_mut());
        return_if!(rc != 0, None);
        pthread_detach(tid);
    }
    Some(())
}

// Keep both bounds local even when the executable exports etext.
core::arch::global_asm!(".hidden __ehdr_start", ".hidden etext");

extern "C" fn worker(_: Ptr) -> Ptr {
    let owner = i64::from(getpid());
    let fd = i64::from(wait_while(&LISTENER, STARTING).cast_signed());
    return_if!(fd < 0, null_mut());
    loop {
        let mut req = Request::default();
        match unsafe { raw(IOCTL, fd, RECV, &raw mut req as i64, 0, 0, 0) } {
            -4 | -2 => continue,
            n if n < 0 => return null_mut(),
            _ => {}
        }
        // Children inherit the filter, not the parent's address space or fd table.
        let mut resp = Response {
            id: req.id,
            ..Response::default()
        };
        if unsafe { raw(TGKILL, owner, req.pid.into(), 0, 0, 0, 0) } != 0 {
            resp.flags = CONTINUE;
        } else {
            match unsafe { dispatch(req.nr.into(), req.args, req.pid) } {
                rc @ -4095..=-1 => resp.error = rc as i32,
                rc => resp.val = rc,
            }
        }
        let send = |r: &mut Response| {
            retry(|| unsafe { raw(IOCTL, fd, SEND, core::ptr::from_mut(r) as i64, 0, 0, 0) })
        };
        let mut rc = send(&mut resp);
        // Pre-5.5 kernels reject CONTINUE. Always answer the caller.
        if rc == -22 && resp.flags == CONTINUE {
            (resp.flags, resp.error) = (0, -38);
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
const ARCH: i64 = if X86 { 0xc000003e } else { 0xc00000b7 };
// Only notification candidates need the instruction pointer check. Other
// syscalls keep the kernel's unconditional-allow fast path.
macro_rules! filter {
    ($($nr:ident),+; $($rule:tt)*) => {
        [load(4), eq(ARCH, 1, 0), ALLOW, load(0), $(eq($nr, CHECK, 0),)+ $($rule)*]
    };
}
fn listen() -> Option<i32> {
    for _ in 0..4 {
        spawn()?;
    }
    let (start, end) = (&raw const __ehdr_start as u64, &raw const etext as u64);
    let mut code = filter! {
        BPF, PERF_EVENT_OPEN, OPENAT, STATFS, FSTATAT, READLINKAT, STATX, ACCESS, ACCESS2,
        CLOSE, DUP, DUP3, MUNMAP, EPOLL_CREATE1, EPOLL_CTL, EPOLL_PWAIT;
        #[cfg(target_arch = "x86_64")] eq(33, CHECK, 0), // dup2
        #[cfg(target_arch = "x86_64")] eq(232, CHECK, 0), // epoll_wait
        // ioctl: only the perf '$' family.
        eq(IOCTL, 0, 4), load(24), Insn::classic(0x54, 0, 0, 0xff00), eq(0x2400, CHECK, 0), ALLOW,
        // mmap: anonymous mappings and fd -1 stay native.
        eq(MMAP, 0, 5), load(40), Insn::classic(0x45, 2, 0, 0x20), load(48), eq(-1, 0, CHECK), ALLOW,
        eq(FCNTL, 0, 4), load(24), eq(0, CHECK, 0), eq(1030, CHECK, 0), ALLOW,
        // Only MEMLOCK compatibility requires notification.
        eq(PRLIMIT64, 0, 3), load(24), eq(8, CHECK, 0), ALLOW,
        eq(SETRLIMIT, 0, 2), load(16), eq(8, CHECK, 0), ALLOW,
        // Server raw calls service the notification without re-entering the
        // listener. Compare both halves even if the image crosses 4 GiB.
        load(12), Insn::classic(0x25, 3, 0, (start >> 32) as u32), eq((start >> 32) as i64, 0, 7),
        load(8), Insn::classic(0x35, 0, 5, start as u32),
        load(12), Insn::classic(0x25, 3, 0, (end >> 32) as u32), eq((end >> 32) as i64, 0, 3),
        load(8), Insn::classic(0x35, 0, 1, end as u32), NOTIFY, ALLOW,
    };
    // Resolve each CHECK directly to the shared IP test (no jump stubs).
    let guard = code.len() - 12;
    for (i, rule) in code[..guard].iter_mut().enumerate() {
        let target = |j| if j == CHECK { (guard - i - 1) as u8 } else { j };
        rule.off = i16::from_ne_bytes(rule.off.to_ne_bytes().map(target));
    }
    let (len, filter) = (code.len() as u16, code.as_ptr());
    let program = Program { len, filter };
    let fd = unsafe {
        return_if!(raw(PRCTL, 38, 1, 0, 0, 0, 0) < 0, None);
        let set = |flags| raw(SECCOMP, 1, flags, &raw const program as i64, 0, 0, 0);
        // Flags: NEW_LISTENER (8) | TSYNC (1) | TSYNC_ESRCH (16).
        // TSYNC_ESRCH distinguishes a failing sibling TID from a listener fd.
        match set(8 | 1 | 16) {
            -22 | -3 => set(8), // old kernel or divergent sibling
            rc => rc,
        }
    };
    (fd >= 0).then_some(fd as i32)
}
pub(super) fn install() -> bool {
    let fd = listen();
    LISTENER.store(fd.unwrap_or(-2).cast_unsigned(), Release);
    wake(&LISTENER, true);
    return_if!(fd.is_none(), false);
    log_output::message(2, b"Using rootless seccomp notification for Go syscalls");
    true
}

// Preload-only entry points. Neither the constructor nor the libc
// interposer belongs in executables that only use the log consumer.
#[cfg(all(feature = "preload", not(test)))]
mod preload {
    use super::*;
    fn arm(refresh: bool) {
        return_if!(!bpftime_runtime::env(c"BPFTIME_GO_SECCOMP", |v| v.is_some()));
        // A single install claim protects both the config refresh and startup.
        let busy = LISTENER
            .compare_exchange(u32::MAX, STARTING, AcqRel, Acquire)
            .is_err();
        return_if!(busy);
        if refresh {
            unsafe { bootstrap(&mut *agent_config().cast_mut()) };
        }
        if !context::active() {
            LISTENER.store((-2i32).cast_unsigned(), Release);
            let msg = b"rootless: syscall server prewarm failed; skipping seccomp";
            return message(4, msg);
        }
        // Complete SHM startup before any worker can re-enter dispatch.
        install();
    }
    #[used]
    #[link_section = ".init_array"]
    static INIT: extern "C" fn() = constructor;
    extern "C" fn constructor() {
        arm(false)
    }
    #[no_mangle]
    unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
        if let Some(flag) = unsafe { resident.as_mut() } {
            *flag = 1
        }
        arm(true)
    }
    bpftime_attach_common::preload_main!(context::dlsym, before = constructor());
}
