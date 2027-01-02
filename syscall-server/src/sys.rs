// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Direct kernel calls used without going through libc interception.
use super::*;
pub(super) use bpftime_runtime::maps::join;
pub(crate) use bpftime_runtime::sys::abi::*;
pub(super) use bpftime_runtime::sys::os::{atexit, getpid, stat};
use core::sync::atomic::AtomicBool;
#[cfg(any(test, all(target_os = "linux", feature = "context")))]
use core::sync::atomic::AtomicU32;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
use core::{fmt::NumBuffer, sync::atomic::Ordering::*};
#[cfg(target_os = "linux")]
pub(super) use core::{mem::MaybeUninit, ptr::from_mut};

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(not(target_os = "macos"))]
pub(super) unsafe fn raw_syscall(
    nr: i64,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
) -> i64 {
    unsafe {
        bpftime_runtime::sys::raw(
            nr as usize,
            [arg0, arg1, arg2, arg3, arg4, arg5].map(|v| v as usize),
        ) as i64
    }
}
#[cfg(all(not(target_os = "macos"), not(native_tests)))]
pub(super) use self::raw_syscall as raw;

// 0 = idle, 1 = disabled, 2 = starting, fd + 3 = active listener descriptor.
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(super) static LISTENER: AtomicU32 = AtomicU32::new(0);

// Nested writes skip the batch. Only the winner borrows the buffer.
pub(super) fn with_output(f: impl FnOnce(&mut log_output::Output<64>)) {
    static BUSY: AtomicBool = AtomicBool::new(false);
    static OUTPUT: Bss<log_output::Output<64>> = Bss::new(log_output::Output::EMPTY);
    try_with(&BUSY, || f(unsafe { &mut *OUTPUT.0.get() }))
}

// 0 = idle, (pid << 1) = initializing, (pid << 1) | 1 = ready for pid, u32::MAX = torn down.
// Reuses runtime's bounded wait_while/wake; a forked child claims its own directory.
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(super) fn synth_dir(cleanup: Option<extern "C" fn()>) -> Option<&'static CStr> {
    static STATE: AtomicU32 = AtomicU32::new(0);
    static DIR: Bss<Path> = Bss::new([0; 4096]);
    let pid = getpid() as u32;
    let (busy, ready) = (pid << 1, (pid << 1) | 1);
    let path = || cstr(unsafe { &*DIR.0.get() });
    let Some(on_exit) = cleanup else {
        let cleared = STATE.compare_exchange(ready, u32::MAX, AcqRel, Acquire);
        return cleared.ok().and_then(|_| path());
    };
    let cur = STATE.load(Acquire);
    return_if!(cur == ready, path());
    if cur != busy && cur != u32::MAX && STATE.compare_exchange(cur, busy, AcqRel, Acquire).is_ok()
    {
        let (mut rng, mut pid_buf, mut rng_buf) = ([0; 4], NumBuffer::new(), NumBuffer::new());
        let ok = linux::getrandom(&mut rng) == 4 && {
            let id = pid.format_into(&mut pid_buf).as_bytes();
            let tag = u32::from_ne_bytes(rng).format_into(&mut rng_buf).as_bytes();
            let dir = unsafe { &mut *DIR.0.get() };
            let pfx = b"/bpftime-synthetic-fs-";
            let put = |tmp: Option<&[u8]>| join(dir, &[tmp.unwrap_or(b"/tmp"), pfx, id, b"-", tag]);
            env(c"TMPDIR", put).is_some() && cstr(dir).is_some_and(|p| io(Io::Mkdir(p, 0o700)) == 0)
        };
        if ok && cur == 0 {
            let _ = atexit(on_exit);
        }
        STATE.store(if ok { ready } else { 0 }, Release);
        wake(&STATE, true);
        return ok.then(path).flatten();
    }
    (wait_while(&STATE, busy) == ready).then(path).flatten()
}

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
#[cfg(target_os = "linux")]
pub(super) type Mask = [u64; 16];
#[cfg(target_os = "linux")]
unsafe extern "C" {
    pub(super) safe fn pthread_sigmask(op: i32, set: Option<&Mask>, old: Option<&mut Mask>) -> i32;
    fn pselect(nr: i32, rd: usize, wr: usize, ex: usize, tm: &[i64; 2], mk: Option<&Mask>) -> i32;
    #[cfg(any(test, feature = "context"))]
    fn regcomp(re: &mut [u64; 32], pattern: Str, flags: i32) -> i32;
    #[cfg(any(test, feature = "context"))]
    fn regexec(re: &mut [u64; 32], text: Str, cnt: usize, mat: &mut [i32; 2], flags: i32) -> i32;
    #[cfg(any(test, feature = "context"))]
    fn regfree(re: &mut [u64; 32]);
}
// Match the complete text against a POSIX extended regex.
// The regex storage stays on the stack; libc owns its compiled state until regfree.
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(super) fn regex_full_match(pat: &CStr, text: &CStr) -> bool {
    let (mut re, mut mat) = ([0u64; 32], [0; 2]);
    return_if!(unsafe { regcomp(&mut re, pat.as_ptr(), 1) != 0 }, false);
    let rc = unsafe { regexec(&mut re, text.as_ptr(), 1, &mut mat, 0) };
    unsafe { regfree(&mut re) };
    rc == 0 && mat == [0, text.count_bytes() as i32]
}

pub(super) fn posix(rc: i32) -> i32 {
    return_if!(rc >= 0, rc);
    bpftime_runtime::errno_slot().set(rc.wrapping_neg());
    -1
}
// The compiled logger probes stdout before accepting the configured sink.
// Only references within the preload library bind here. The host keeps its
// own isatty, including normal errno reporting.
#[export_name = "__wrap_isatty"]
#[cfg_attr(not(target_os = "linux"), allow(unused))]
pub(super) extern "C" fn terminal(fd: i32) -> i32 {
    #[cfg(target_os = "linux")]
    return i32::from(unsafe { linux::ioctl_arg(fd, TCGETS, [0u64; 8].as_mut_ptr() as _) == 0 });
    #[cfg(not(target_os = "linux"))]
    0
}
#[no_mangle]
pub(super) extern "C" fn bpftime_epoll_create() -> i32 {
    // The allocator must see the local epoll slots before choosing a descriptor.
    bpftime_epoll_hook(Some(local_epoll::is_epoll));
    let fd = bpftime_reserve_fd();
    let err = if fd == -super::ENOSPC {
        fd
    } else {
        -super::EINVAL
    };
    return_if!(fd < 0, posix(err));
    return_if!(local_epoll::create(fd) >= 0, fd);
    bpftime_release_fd(fd);
    posix(-super::ENOSPC)
}
#[no_mangle]
pub(super) extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, || data, true))
}
// Poll local ringbuf/perf registrations alongside an optional host wait.
#[cfg(target_os = "linux")]
type Ev = MaybeUninit<Event>;
#[cfg(target_os = "linux")]
pub(super) fn wait_events(ep: u64, out: &mut [Ev], ms: i32, host: impl Fn() -> i32) -> i32 {
    let deadline = (ms > 0).then(|| clock(1) + ms as u64 * 1_000_000);
    // Block SIGINT and SIGTERM between scans. pselect temporarily restores
    // the original signal mask and reports a pending stop as EINTR.
    let (mut stop, mut old) = ([0; 16], [0; 16]);
    stop[0] = (1 << 1) | (1 << 14);
    let mask = (ms != 0 && pthread_sigmask(0, Some(&stop), Some(&mut old)) == 0).then_some(&old);
    let rc = (|| loop {
        return_if!(!local_epoll::live(ep), -EBADF);
        let rc = host();
        return_if!(!local_epoll::live(ep), -EBADF);
        return_if!(rc != 0, rc);
        let ready = local_epoll::poll(ep, out.len() as i32, |idx, data| {
            if let Some(slot) = out.get_mut(idx) {
                slot.write(Event { events: 1, data });
            }
        });
        let expired = deadline.is_some_and(|end| clock(1) >= end);
        return_if!(ready != 0 || ms == 0 || expired, ready);
        let rc = unsafe { pselect(0, 0, 0, 0, &[0, 1_000_000], mask) };
        return_if!(rc < 0, native(rc));
    })();
    if let Some(saved) = mask {
        let _ = pthread_sigmask(2, Some(saved), None);
    }
    rc
}
/// # Safety
/// `out` must be writable for `max` `Event` elements when `max > 0`.
#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn bpftime_epoll_wait(fd: i32, out: *mut Event, max: i32, ms: i32) -> i32 {
    return_if!(ms < -1 || max <= 0, posix(-super::EINVAL));
    return_if!(out.is_null(), posix(-14));
    let ep = some_or_return!(local_epoll::owner(fd), posix(-EBADF));
    let dst = unsafe { core::slice::from_raw_parts_mut(out.cast(), max as usize) };
    posix(wait_events(ep, dst, ms, || 0))
}

pub(super) fn kind(st: [u64; 6]) -> u32 {
    st[3] as u32 & S_IFMT as u32
}

// Each row binds a typed file operation to its kernel arguments.
macro_rules! file_ops {
    ($($op:ident($($arg:ident: $ty:ty),*) => $nr:ident $args:expr;)*) => {
        #[cfg_attr(not(any(test, feature = "context")), allow(dead_code))]
        pub(super) enum Io<'a> { $($op($($ty),*)),* }
        #[cfg(not(target_os = "macos"))]
        #[inline]
        pub(super) fn io(op: Io<'_>) -> i64 {
            let (nr, [a, b, c, d]) = match op { $(Io::$op($($arg),*) => ($nr, $args)),* };
            // SAFETY: paths are NUL-terminated, buffers are exclusive, borrows are synchronous.
            unsafe { raw(nr, a, b, c, d, 0, 0) }
        }
    };
}
file_ops! {
    Open(p: &'a CStr, f: i64, m: i64) => SYS_OPENAT [AT_FDCWD as i64, p.as_ptr() as i64, f, m];
    Read(fd: i64, s: &'a mut [u8]) => SYS_READ [fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Write(fd: i64, s: &'a [u8]) => SYS_WRITE [fd, s.as_ptr() as i64, s.len() as i64, 0];
    Send(fd: i64, s: &'a [u8]) => SYS_SENDTO [fd, s.as_ptr() as i64, s.len() as i64, (MSG_NOSIGNAL | MSG_DONTWAIT) as i64];
    Mkdir(p: &'a CStr, m: i64) => SYS_MKDIRAT [AT_FDCWD as i64, p.as_ptr() as i64, m, 0];
    Unlink(fd: i64, p: &'a CStr, f: i64) => SYS_UNLINKAT [fd, p.as_ptr() as i64, f, 0];
    Rename(s: &'a CStr, d: &'a CStr) => SYS_RENAMEAT [AT_FDCWD as i64, s.as_ptr() as _, AT_FDCWD as i64, d.as_ptr() as _];
    Lock(fd: i64) => SYS_FLOCK [fd, (LOCK_EX | LOCK_NB) as i64, 0, 0];
    Rewind(fd: i64) => SYS_LSEEK [fd, 0, 0, 0];
    ReadOnly(fd: i64) => SYS_FCHMOD [fd, 0o400, 0, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => SYS_PPOLL [from_mut(p) as _, 1, from_mut(t) as _, 0];
    Dup1(fd: i32) => SYS_DUP [fd.into(), 0, 0, 0];
    Dup3(fd: i32, to: i32, f: i32) => SYS_DUP3 [fd.into(), to.into(), f.into(), 0];
    EventFd() => SYS_EVENTFD2 [0, (O_CLOEXEC | O_NONBLOCK) as i64, 0, 0];
}
#[repr(C)]
pub(super) struct PollFd(pub i32, pub i16, pub i16);
pub(super) struct Fd(pub i64);
impl Fd {
    pub(crate) fn new(fd: i64) -> Result<Self, i64> {
        (fd >= 0).then(|| Self(fd)).ok_or(fd)
    }
    #[cfg(any(test, feature = "context"))]
    pub fn read(&self, buf: &mut [u8]) -> Option<usize> {
        usize::try_from(retry(|| io(Io::Read(self.0, buf)))).ok()
    }
}
impl Drop for Fd {
    fn drop(&mut self) {
        bpftime_runtime::sys::close(self.0 as i32);
    }
}
#[cfg(any(test, feature = "context"))]
pub(super) fn retry(mut op: impl FnMut() -> i64) -> i64 {
    loop {
        let n = op();
        return_if!(n != -(EINTR as i64), n);
    }
}
pub(super) fn cstr(bytes: &[u8]) -> Option<&CStr> {
    CStr::from_bytes_until_nul(bytes).ok()
}
pub(super) fn open_cstr(path: &CStr, flags: i64, mode: i64) -> Result<Fd, i64> {
    Fd::new(io(Io::Open(path, flags | i64::from(O_CLOEXEC), mode)))
}

// Darwin builds the standalone command-line consumers only.
#[cfg(target_os = "macos")]
pub(super) fn io(op: Io<'_>) -> i64 {
    unsafe extern "C" {
        fn open(path: Str, flags: i32, ...) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, len: usize) -> isize;
        fn mkdir(path: Str, mode: u16) -> i32;
        fn rename(from: Str, to: Str) -> i32;
        safe fn flock(fd: i32, flags: i32) -> i32;
    }
    const LOG: i32 = O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC;
    let rc = match op {
        Io::Open(p, f, m) if f & i64::from(O_APPEND) != 0 => {
            unsafe { open(p.as_ptr(), LOG, m as i32) }.into()
        }
        Io::Write(fd, s) => (unsafe { write(fd as i32, s.as_ptr().cast(), s.len()) }) as i64,
        Io::Mkdir(p, m) => unsafe { mkdir(p.as_ptr(), m as u16) }.into(),
        Io::Rename(p, q) => unsafe { rename(p.as_ptr(), q.as_ptr()) }.into(),
        Io::Lock(fd) => flock(fd as i32, LOCK_EX | LOCK_NB).into(),
        _ => return -78,
    };
    return_if!(rc < 0, -i64::from(host_errno()));
    rc
}

#[test]
fn concurrent_init_waits_for_setup() {
    use std::{sync::mpsc, thread, time::Duration};
    for ready in [true, false] {
        let state = AtomicU32::new(0);
        thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            let setup = || {
                let state = &state;
                scope.spawn(move || {
                    let contended = || {
                        tx.send(None).expect("send");
                        false
                    };
                    let result = init_once(state, contended, || panic!("duplicate setup"));
                    tx.send(Some(result)).expect("send");
                });
                assert_eq!(rx.recv().expect("recv"), None);
                assert_eq!(
                    rx.recv_timeout(Duration::from_millis(50)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                ready
            };
            assert_eq!(init_once(&state, || false, setup), ready);
            assert_eq!(rx.recv().expect("recv"), Some(ready));
        });
    }
}
