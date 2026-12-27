// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::CStr;

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(not(target_os = "macos"))]
pub(super) unsafe fn raw_syscall(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    unsafe { bpftime_runtime::sys::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
}
#[cfg(all(not(target_os = "macos"), not(native_tests)))]
pub(super) use raw_syscall as raw;

pub(super) const DARWIN: bool = cfg!(target_os = "macos");
pub(super) const X86: bool = cfg!(target_arch = "x86_64");

#[test]
fn concurrent_init_waits_for_setup() {
    use bpftime_runtime::init_once;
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

#[cfg(any(test, all(target_os = "linux", feature = "context")))]
use core::sync::atomic::AtomicU32;
// 0 = idle, 1 = disabled, 2 = starting, fd + 3 = active listener descriptor.
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(super) static LISTENER: AtomicU32 = AtomicU32::new(0);

// Linux syscall numbers for x86-64 and the generic ABI, respectively.
macro_rules! numbers {
    ($($name:ident: $x86:literal, $generic:literal;)*) => {
        $(pub(crate) const $name: i64 = if X86 { $x86 } else { $generic };)*
    };
}
pub(super) const AT_FDCWD: i64 = -100;
pub(super) const CLOEXEC: i32 = 0o2000000;
const ARM64: bool = cfg!(target_arch = "aarch64");
#[cfg(any(test, feature = "context"))]
pub(super) const DIRECTORY: i64 = if ARM64 { 0o40000 } else { 0o200000 };
pub(super) const NOFOLLOW: i64 = if ARM64 { 0o100000 } else { 0o400000 };

#[repr(C)]
#[derive(Default)]
pub(super) struct Stat(pub(super) [u64; 18]);
impl Stat {
    pub(crate) fn kind(&self) -> u32 {
        let linux = self.0[if X86 { 3 } else { 2 }];
        let mode = if DARWIN { self.0[0] >> 32 } else { linux };
        mode as u32 & 0o170000
    }
    pub(crate) fn size(&self) -> usize {
        self.0[if DARWIN { 12 } else { 6 }] as usize
    }
    pub(crate) fn same(&self, other: &Self) -> bool {
        let mask = if DARWIN { 0xffffffff } else { u64::MAX };
        self.0[0] & mask == other.0[0] & mask && self.0[1] == other.0[1]
    }
    pub fn fd(fd: i64) -> Option<Self> {
        let mut s = Self::default();
        (io(Io::Stat(fd, &mut s)) == 0).then_some(s)
    }
    pub fn path(name: &CStr, flags: i64) -> Result<Self, i32> {
        let mut s = Self::default();
        let rc = io(Io::StatAt(name, &mut s, flags));
        (rc == 0).then_some(s).ok_or(rc as i32)
    }
}
// Each row binds a typed file operation to its kernel arguments. In
// particular the caller never supplies a separate buffer length.
macro_rules! file_ops {
    ($($op:ident($($arg:ident: $ty:ty),*) => $nr:ident($x:literal, $g:literal) $args:expr;)*) => {
        numbers! { $($nr: $x, $g;)* }
        #[cfg_attr(not(any(test, feature = "context")), allow(dead_code))]
        pub(super) enum Io<'a> { $($op($($ty),*)),* }
        #[cfg(not(target_os = "macos"))]
        #[inline]
        pub(super) fn io(op: Io<'_>) -> i64 {
            let (nr, [a, b, c, d]) = match op { $(Io::$op($($arg),*) => ($nr, $args)),* };
            // SAFETY: all paths are terminated, output buffers are exclusive
            // and the kernel consumes these borrows synchronously.
            unsafe { raw(nr, a, b, c, d, 0, 0) }
        }
    };
}
file_ops! {
    Open(p: &'a CStr, f: i64, m: i64) => OPENAT(257, 56) [AT_FDCWD, p.as_ptr() as i64, f, m];
    Close(fd: i64) => CLOSE(3, 57) [fd, 0, 0, 0];
    Stat(fd: i64, st: &'a mut Stat) => FSTAT(5, 80) [fd, &raw mut *st as i64, 0, 0];
    StatAt(p: &'a CStr, st: &'a mut Stat, f: i64) => FSTATAT(262, 79)
        [AT_FDCWD, p.as_ptr() as i64, &raw mut *st as i64, f];
    Read(fd: i64, s: &'a mut [u8]) => READ(0, 63) [fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Link(p: &'a CStr, s: &'a mut [u8]) => READLINKAT(267, 78)
        [AT_FDCWD, p.as_ptr() as i64, s.as_mut_ptr() as i64, s.len() as i64];
    Random(n: &'a mut u32) => GETRANDOM(318, 278) [&raw mut *n as i64, 4, 0, 0];
    Write(fd: i64, s: &'a [u8]) => WRITE(1, 64) [fd, s.as_ptr() as i64, s.len() as i64, 0];
    // MSG_NOSIGNAL | MSG_DONTWAIT
    Send(fd: i64, s: &'a [u8]) => SENDTO(44, 206)
        [fd, s.as_ptr() as i64, s.len() as i64, 0x4000 | 0x40];
    Mkdir(p: &'a CStr, m: i64) => MKDIRAT(258, 34) [AT_FDCWD, p.as_ptr() as i64, m, 0];
    Unlink(fd: i64, p: &'a CStr, f: i64) => UNLINKAT(263, 35) [fd, p.as_ptr() as i64, f, 0];
    Rename(p: &'a CStr, q: &'a CStr) => RENAMEAT(264, 38)
        [AT_FDCWD, p.as_ptr() as i64, AT_FDCWD, q.as_ptr() as i64];
    Lock(fd: i64) => FLOCK(73, 32) [fd, 2 | 4, 0, 0];
    Dup(fd: i64) => FCNTL(72, 25) [fd, 1030, 3, 0];
    Truncate(fd: i64) => FTRUNCATE(77, 46) [fd, 0, 0, 0];
    Rewind(fd: i64) => LSEEK(8, 62) [fd, 0, 0, 0];
    ReadOnly(fd: i64) => FCHMOD(91, 52) [fd, 0o400, 0, 0];
    Terminal(fd: i32, buf: &'a mut [u64; 8]) => IOCTL(16, 29)
        [fd.into(), 0x5401, buf.as_mut_ptr() as i64, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => PPOLL(271, 73)
        [&raw mut *p as i64, 1, t.as_mut_ptr() as i64, 0];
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
#[cfg(any(test, feature = "context"))]
pub(super) fn retry(mut op: impl FnMut() -> i64) -> i64 {
    loop {
        let n = op();
        bpftime_runtime::return_if!(n != -4, n);
    }
}
impl Drop for Fd {
    fn drop(&mut self) {
        io(Io::Close(self.0));
    }
}
pub(super) fn cstr(bytes: &[u8]) -> Option<&CStr> {
    CStr::from_bytes_until_nul(bytes).ok()
}
pub(super) fn open_cstr(path: &CStr, flags: i64, mode: i64) -> Result<Fd, i64> {
    Fd::new(io(Io::Open(path, flags | i64::from(CLOEXEC), mode)))
}

pub(super) fn join(buf: &mut [u8], parts: &[&[u8]]) -> Option<usize> {
    parts.iter().try_fold(0, |at, part| append(buf, at, part))
}

// Append to a NUL-terminated path, keeping the terminator even on errors.
pub(super) fn append(buf: &mut [u8], at: usize, bytes: &[u8]) -> Option<usize> {
    let end = at.checked_add(bytes.len())?;
    *buf.get_mut(end)? = 0;
    buf.get_mut(at..end)?.copy_from_slice(bytes);
    Some(end)
}

// Darwin builds the standalone command-line consumers only. Keep their
// native file and console output when the Linux raw entry is unavailable.
#[cfg(target_os = "macos")]
pub(super) fn io(op: Io<'_>) -> i64 {
    type Name = *const core::ffi::c_char;
    unsafe extern "C" {
        fn open(path: Name, flags: i32, ...) -> i32;
        safe fn close(fd: i32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, len: usize) -> isize;
        fn mkdir(path: Name, mode: u16) -> i32;
        fn rename(from: Name, to: Name) -> i32;
        safe fn flock(fd: i32, flags: i32) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
        safe fn fstat(fd: i32, st: &mut Stat) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "lstat$INODE64")]
        fn lstat(path: Name, st: *mut Stat) -> i32;
    }
    // WRONLY | CREAT | APPEND | NONBLOCK | NOFOLLOW | CLOEXEC
    const LOG_FLAGS: i32 = 1 | 0x200 | 8 | 4 | 0x100 | 0x1000000;
    let rc = match op {
        Io::Open(p, f, m) if f & 0o2000 != 0 => {
            unsafe { open(p.as_ptr(), LOG_FLAGS, m as i32) }.into()
        }
        Io::Close(fd) => close(fd as i32).into(),
        Io::Write(fd, s) => (unsafe { write(fd as i32, s.as_ptr().cast(), s.len()) }) as i64,
        Io::Mkdir(p, m) => unsafe { mkdir(p.as_ptr(), m as u16) }.into(),
        Io::Rename(p, q) => unsafe { rename(p.as_ptr(), q.as_ptr()) }.into(),
        Io::Lock(fd) => flock(fd as i32, 2 | 4).into(),
        Io::Stat(fd, st) => fstat(fd as i32, st).into(),
        Io::StatAt(p, st, _) => unsafe { lstat(p.as_ptr(), st) }.into(),
        _ => return -78,
    };
    bpftime_runtime::return_if!(rc < 0, -i64::from(super::host_errno()));
    rc
}
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
numbers! {
    STATFS: 137, 43; EVENTFD2: 290, 19; STATX: 332, 291; ACCESS: 269, 48;
    PERF_EVENT_OPEN: 298, 241; BPF: 321, 280; DUP: 32, 23; DUP3: 292, 24;
    MMAP: 9, 222; MUNMAP: 11, 215; PRLIMIT64: 302, 261; SETRLIMIT: 160, 164;
    EPOLL_CREATE1: 291, 20; EPOLL_CTL: 233, 21; EPOLL_PWAIT: 281, 22;
    ACCESS2: 439, 439;
}
