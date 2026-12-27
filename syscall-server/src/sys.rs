// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::CStr;
pub(super) use bpftime_runtime::maps::join;
pub(super) use bpftime_runtime::sys::{abi, os::stat};

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(not(target_os = "macos"))]
pub(super) unsafe fn raw_syscall(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    unsafe { bpftime_runtime::sys::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
}
#[cfg(all(not(target_os = "macos"), not(native_tests)))]
pub(super) use raw_syscall as raw;

#[cfg(any(test, all(target_os = "linux", feature = "context")))]
pub(super) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
// 0 = idle, 1 = disabled, 2 = starting, fd + 3 = active listener descriptor.
pub(super) static LISTENER: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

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
    Dup(fd: i64) => SYS_FCNTL [fd, abi::F_DUPFD_CLOEXEC as i64, 3, 0];
    Rewind(fd: i64) => SYS_LSEEK [fd, 0, 0, 0];
    ReadOnly(fd: i64) => SYS_FCHMOD [fd, 0o400, 0, 0];
    Terminal(fd: i32, buf: &'a mut [u64; 8]) => SYS_IOCTL [fd.into(), 0x5401, buf.as_mut_ptr() as i64, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => SYS_PPOLL [&raw mut *p as i64, 1, t.as_mut_ptr() as i64, 0];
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
        bpftime_runtime::return_if!(n != -(abi::EINTR as i64), n);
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
    type Name = *const core::ffi::c_char;
    unsafe extern "C" {
        fn open(path: Name, flags: i32, ...) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, len: usize) -> isize;
        fn mkdir(path: Name, mode: u16) -> i32;
        fn rename(from: Name, to: Name) -> i32;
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
    bpftime_runtime::return_if!(rc < 0, -i64::from(super::host_errno()));
    rc
}
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(crate) use abi::{
    SYS_BPF as BPF, SYS_CLOSE as CLOSE, SYS_DUP as DUP, SYS_DUP2 as DUP2, SYS_DUP3 as DUP3,
    SYS_EPOLL_CREATE1 as EPOLL_CREATE1, SYS_EPOLL_CTL as EPOLL_CTL, SYS_EPOLL_PWAIT as EPOLL_PWAIT,
    SYS_EPOLL_WAIT as EPOLL_WAIT, SYS_EVENTFD2 as EVENTFD2, SYS_FACCESSAT as ACCESS,
    SYS_FACCESSAT2 as ACCESS2, SYS_FCNTL as FCNTL, SYS_IOCTL as IOCTL, SYS_MEMFD_CREATE as MEMFD,
    SYS_MMAP as MMAP, SYS_MUNMAP as MUNMAP, SYS_NEWFSTATAT as FSTATAT, SYS_OPENAT as OPENAT,
    SYS_PERF_EVENT_OPEN as PERF_EVENT_OPEN, SYS_PRCTL as PRCTL, SYS_PRLIMIT64 as PRLIMIT64,
    SYS_READLINKAT as READLINKAT, SYS_SECCOMP as SECCOMP, SYS_SETRLIMIT as SETRLIMIT,
    SYS_STATFS as STATFS, SYS_STATX as STATX, SYS_TGKILL as TGKILL,
};

#[test]
fn concurrent_init_waits_for_setup() {
    use bpftime_runtime::init_once;
    use core::sync::atomic::AtomicU32;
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
