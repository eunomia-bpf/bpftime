// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Direct kernel calls used without going through libc interception.
use super::*;
pub(super) use bpftime_runtime::maps::join;
pub(super) use bpftime_runtime::sys::{abi, os::getpid, os::stat};
#[cfg(target_os = "linux")]
use core::mem::MaybeUninit;
use core::sync::atomic::AtomicBool;
#[cfg(any(test, target_os = "linux"))]
use core::sync::atomic::AtomicU32;

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(not(target_os = "macos"))]
pub(super) unsafe fn raw_syscall(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    unsafe { bpftime_runtime::sys::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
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

// Only the owner of LOCK accesses the path and its creator PID.
#[cfg(target_os = "linux")]
pub(super) fn synth_dir<T>(f: impl FnOnce(&mut Path, &mut i32, i32) -> T) -> T {
    static LOCK: AtomicU32 = AtomicU32::new(0);
    static DIR: Bss<(Path, i32)> = Bss::new(([0; 4096], 0));
    let pid = getpid();
    let _guard = lock(&LOCK, pid as u32);
    let (path, owner) = unsafe { &mut *DIR.0.get() };
    f(path, owner, pid)
}

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
#[cfg(target_os = "linux")]
pub(super) type Mask = [u64; 16];
unsafe extern "C" {
    pub(super) safe fn atexit(f: extern "C" fn()) -> i32;
    #[cfg(target_os = "linux")]
    pub(super) safe fn pthread_sigmask(how: i32, s: Option<&Mask>, o: Option<&mut Mask>) -> i32;
    #[cfg(target_os = "linux")]
    fn pselect(n: i32, r: Ptr, w: Ptr, e: Ptr, t: &[i64; 2], mask: Option<&Mask>) -> i32;
}

pub(super) fn posix(rc: i32) -> i32 {
    return_if!(rc >= 0, rc);
    bpftime_runtime::errno_slot().set(rc.wrapping_neg());
    -1
}
pub(super) fn emit_log(level: i32, bytes: &[u8]) {
    log_emit(level, bytes)
}
// The compiled logger probes stdout before accepting the configured sink.
// Only references within the preload library bind here. The host keeps its
// own isatty, including normal errno reporting.
#[export_name = "__wrap_isatty"]
pub(super) extern "C" fn terminal(fd: i32) -> i32 {
    i32::from(io(Io::Terminal(fd, &mut [0; 8])) == 0)
}
#[no_mangle]
pub(super) extern "C" fn bpftime_epoll_create() -> i32 {
    // The allocator must see the local epoll slots before choosing a descriptor.
    unsafe { bpftime_epoll_hook(Some(local_epoll::is_epoll)) };
    let fd = bpftime_reserve_fd();
    return_if!(fd < 0, posix(if fd == -ENOSPC { fd } else { -EINVAL }));
    return_if!(local_epoll::create(fd) >= 0, fd);
    unsafe { bpftime_release_fd(fd) };
    posix(-ENOSPC)
}
#[no_mangle]
pub(super) extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, || data, true))
}
#[cfg(target_os = "linux")]
fn wait_events(ep: u64, out: &mut [MaybeUninit<Event>], ms: i32, host: impl Fn() -> i32) -> i32 {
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
        let n = local_epoll::poll(ep, out.len() as i32, |i, data| {
            out[i].write(Event { events: 1, data });
        });
        let expired = deadline.is_some_and(|end| clock(1) >= end);
        return_if!(n != 0 || ms == 0 || expired, n);
        let rc = unsafe { pselect(0, null_mut(), null_mut(), null_mut(), &[0, 1_000_000], mask) };
        return_if!(rc < 0, native(rc));
    })();
    let _ = mask.map(|m| pthread_sigmask(2, Some(m), None));
    rc
}
/// # Safety
/// `out` must be writable for `max` `Event` elements for the duration of the wait.
#[cfg(target_os = "linux")]
pub unsafe fn wait_local(e: u64, out: *mut Event, max: i32, t: i32, f: impl Fn() -> i32) -> i32 {
    return_if!(max <= 0, -EINVAL);
    return_if!(out.is_null(), -14);
    let dst = unsafe { core::slice::from_raw_parts_mut(out.cast(), max as usize) };
    wait_events(e, dst, t, f)
}
/// # Safety
/// `out` must be writable for `max` `Event` elements when `max > 0`.
#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn bpftime_epoll_wait(fd: i32, out: *mut Event, max: i32, t: i32) -> i32 {
    return_if!(t < -1 || max <= 0, posix(-EINVAL));
    let ep = some_or_return!(local_epoll::owner(fd), posix(-EBADF));
    posix(unsafe { wait_local(ep, out, max, t, || 0) })
}

pub(super) const AT_FDCWD: i64 = abi::AT_FDCWD as i64;
pub(super) use abi::O_CLOEXEC as CLOEXEC;
#[cfg(any(test, feature = "context"))]
pub(super) const DIRECTORY: i64 = abi::O_DIRECTORY as i64;
pub(super) const NOFOLLOW: i64 = abi::O_NOFOLLOW as i64;

pub(super) fn kind(st: [u64; 6]) -> u32 {
    st[3] as u32 & abi::S_IFMT as u32
}

// Each row binds a typed file operation to its kernel arguments.
macro_rules! file_ops {
    ($($op:ident($($arg:ident: $ty:ty),*) => $nr:ident $args:expr;)*) => {
        #[cfg_attr(not(any(test, feature = "context")), allow(dead_code))]
        pub(super) enum Io<'a> { $($op($($ty),*)),* }
        #[cfg(not(target_os = "macos"))]
        #[inline]
        pub(super) fn io(op: Io<'_>) -> i64 {
            let (nr, [a, b, c, d]) = match op { $(Io::$op($($arg),*) => (abi::$nr, $args)),* };
            // SAFETY: paths are NUL-terminated, buffers are exclusive, borrows are synchronous.
            unsafe { raw(nr, a, b, c, d, 0, 0) }
        }
    };
}
file_ops! {
    Open(p: &'a CStr, f: i64, m: i64) => SYS_OPENAT [AT_FDCWD, p.as_ptr() as i64, f, m];
    Read(fd: i64, s: &'a mut [u8]) => SYS_READ [fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Write(fd: i64, s: &'a [u8]) => SYS_WRITE [fd, s.as_ptr() as i64, s.len() as i64, 0];
    Send(fd: i64, s: &'a [u8]) => SYS_SENDTO [fd, s.as_ptr() as i64, s.len() as i64, 0x4040]; // MSG_NOSIGNAL | MSG_DONTWAIT
    Mkdir(p: &'a CStr, m: i64) => SYS_MKDIRAT [AT_FDCWD, p.as_ptr() as i64, m, 0];
    Unlink(fd: i64, p: &'a CStr, f: i64) => SYS_UNLINKAT [fd, p.as_ptr() as i64, f, 0];
    Rename(p: &'a CStr, q: &'a CStr) => SYS_RENAMEAT [AT_FDCWD, p.as_ptr() as i64, AT_FDCWD, q.as_ptr() as i64];
    Lock(fd: i64) => SYS_FLOCK [fd, 6, 0, 0];
    GetFd(fd: i32) => SYS_FCNTL [fd.into(), 1, 0, 0];
    DupFd(fd: i32, c: bool, a: i64) => SYS_FCNTL [fd.into(), if c { abi::F_DUPFD_CLOEXEC as i64 } else { 0 }, a, 0];
    Rewind(fd: i64) => SYS_LSEEK [fd, 0, 0, 0];
    ReadOnly(fd: i64) => SYS_FCHMOD [fd, 0o400, 0, 0];
    Terminal(fd: i32, buf: &'a mut [u64; 8]) => SYS_IOCTL [fd.into(), 0x5401, buf.as_mut_ptr() as i64, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => SYS_PPOLL [&raw mut *p as i64, 1, t.as_mut_ptr() as i64, 0];
    Dup1(fd: i32) => SYS_DUP [fd.into(), 0, 0, 0];
    Dup3(fd: i32, to: i32, f: i32) => SYS_DUP3 [fd.into(), to.into(), f.into(), 0];
    EventFd() => SYS_EVENTFD2 [0, (CLOEXEC | abi::O_NONBLOCK).into(), 0, 0];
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
        return_if!(n != -(abi::EINTR as i64), n);
    }
}
pub(super) fn cstr(bytes: &[u8]) -> Option<&CStr> {
    CStr::from_bytes_until_nul(bytes).ok()
}
pub(super) fn open_cstr(path: &CStr, flags: i64, mode: i64) -> Result<Fd, i64> {
    Fd::new(io(Io::Open(path, flags | i64::from(CLOEXEC), mode)))
}

// Darwin builds the standalone command-line consumers only.
#[cfg(target_os = "macos")]
pub(super) fn io(op: Io<'_>) -> i64 {
    use abi::*;
    unsafe extern "C" {
        fn open(path: Str, flags: i32, ...) -> i32;
        fn write(fd: i32, buf: *const c_void, len: usize) -> isize;
        fn mkdir(path: Str, mode: u16) -> i32;
        fn rename(from: Str, to: Str) -> i32;
        safe fn flock(fd: i32, flags: i32) -> i32;
    }
    const LOG: i32 = O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC;
    let rc = match op {
        Io::Open(p, f, m) if f & 0o2000 != 0 => unsafe { open(p.as_ptr(), LOG, m as i32) }.into(),
        Io::Write(fd, s) => (unsafe { write(fd as i32, s.as_ptr().cast(), s.len()) }) as i64,
        Io::Mkdir(p, m) => unsafe { mkdir(p.as_ptr(), m as u16) }.into(),
        Io::Rename(p, q) => unsafe { rename(p.as_ptr(), q.as_ptr()) }.into(),
        Io::Lock(fd) => flock(fd as i32, 6).into(),
        _ => return -78,
    };
    return_if!(rc < 0, -i64::from(host_errno()));
    rc
}
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(crate) use abi::{
    SYS_BPF as BPF, SYS_CLOSE as CLOSE, SYS_DUP as DUP, SYS_DUP2 as DUP2, SYS_DUP3 as DUP3,
    SYS_EPOLL_CREATE1 as EPOLL_CREATE1, SYS_EPOLL_CTL as EPOLL_CTL, SYS_EPOLL_PWAIT as EPOLL_PWAIT,
    SYS_EPOLL_WAIT as EPOLL_WAIT, SYS_FACCESSAT as ACCESS, SYS_FACCESSAT2 as ACCESS2,
    SYS_FCNTL as FCNTL, SYS_IOCTL as IOCTL, SYS_MEMFD_CREATE as MEMFD, SYS_MMAP as MMAP,
    SYS_MUNMAP as MUNMAP, SYS_NEWFSTATAT as FSTATAT, SYS_OPENAT as OPENAT,
    SYS_PERF_EVENT_OPEN as PERF_EVENT_OPEN, SYS_PRLIMIT64 as PRLIMIT64,
    SYS_READLINKAT as READLINKAT, SYS_SETRLIMIT as SETRLIMIT, SYS_STATFS as STATFS,
    SYS_STATX as STATX,
};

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
                        tx.send(None).unwrap();
                        false
                    };
                    let result = init_once(state, contended, || panic!("duplicate setup"));
                    tx.send(Some(result)).unwrap();
                });
                assert_eq!(rx.recv().unwrap(), None);
                assert_eq!(
                    rx.recv_timeout(Duration::from_millis(50)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                ready
            };
            assert_eq!(init_once(&state, || false, setup), ready);
            assert_eq!(rx.recv().unwrap(), Some(ready));
        });
    }
}
