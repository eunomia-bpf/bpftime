// SPDX-License-Identifier: MIT
use super::CStr;

// Keep small error guards at the call site, as in the runtime.
macro_rules! return_if {
    ($condition:expr $(, $value:expr)?) => {
        if $condition {
            return $($value)?;
        }
    };
}
pub(super) use return_if;

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(all(not(target_os = "macos"), not(native_tests)))]
pub(super) use bpftime_perf_event::raw;
pub(super) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(target_os = "macos")]
const UL_COMPARE_AND_WAIT: u32 = 1 | 0x01000000; // ULF_NO_ERRNO
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn __ulock_wait(op: u32, addr: *mut u32, value: u64, timeout: u32) -> i32;
    fn __ulock_wake(op: u32, addr: *mut u32, value: u64) -> i32;
}

// The kernel checks the expected word before sleeping. Callers recheck
// their predicate after every return, including EINTR, EAGAIN and spurious wakes.
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) fn wait_word(word: *mut u32, expected: u32) {
    signal_word(word, expected, false)
}
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) fn wake_word(word: *mut u32, count: i32) {
    signal_word(word, count as u32, true)
}
#[cfg(any(test, feature = "context", feature = "notifier"))]
fn signal_word(word: *mut u32, value: u32, wake: bool) {
    #[cfg(target_os = "linux")]
    unsafe {
        // FUTEX_WAIT_PRIVATE / FUTEX_WAKE_PRIVATE
        let op = if wake { 129 } else { 128 };
        raw(FUTEX, word as i64, op, value.into(), 0, 0, 0);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        if wake {
            let flags = if value == 1 { 0 } else { 0x100 }; // ULF_WAKE_ALL
            __ulock_wake(UL_COMPARE_AND_WAIT | flags, word, 0);
        } else {
            __ulock_wait(UL_COMPARE_AND_WAIT, word, value.into(), 0);
        }
    }
}

// Only the winner runs setup. A failed attempt allows a later call to retry,
// but callers already waiting for it must observe the published result.
#[cfg(any(test, all(feature = "context", target_os = "linux")))]
pub(super) fn init_once(
    state: &core::sync::atomic::AtomicI32,
    recursive: impl FnOnce() -> bool,
    setup: impl FnOnce() -> bool,
) -> bool {
    use core::sync::atomic::Ordering::{AcqRel, Acquire, Release};
    let mut current = state.load(Acquire);
    if current == 0 {
        match state.compare_exchange(0, 1, AcqRel, Acquire) {
            Ok(_) => {
                let ready = setup();
                state.store(if ready { 2 } else { 0 }, Release);
                wake_word(state.as_ptr().cast(), i32::MAX);
                return ready;
            }
            Err(observed) => current = observed,
        }
    }
    // A recursive call from setup cannot wait on itself.
    return_if!(current == 1 && recursive(), false);
    while current == 1 {
        wait_word(state.as_ptr().cast(), 1);
        current = state.load(Acquire);
    }
    current == 2
}

#[test]
fn concurrent_init_waits_for_setup() {
    extern crate std;
    use std::{
        sync::{atomic::AtomicI32, mpsc},
        thread,
        time::Duration,
    };

    for ready in [true, false] {
        let state = AtomicI32::new(0);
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

#[cfg(all(
    target_os = "linux",
    any(test, feature = "context", feature = "notifier")
))]
pub(super) static LISTENER: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(-1);

// Process-local mutex. Preserve the contended state on the slow path
// so each owner wakes another sleeper even if a new caller acquired first.
#[cfg(all(
    target_os = "linux",
    any(test, feature = "context", feature = "notifier")
))]
pub(super) fn with_lock<T>(word: &core::sync::atomic::AtomicU32, f: impl FnOnce() -> T) -> T {
    use core::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    const UNLOCKED: u32 = 0;
    const LOCKED: u32 = 1;
    const CONTENDED: u32 = 2;
    if word
        .compare_exchange(UNLOCKED, LOCKED, Acquire, Relaxed)
        .is_err()
    {
        while word.swap(CONTENDED, Acquire) != UNLOCKED {
            wait_word(word.as_ptr(), CONTENDED);
        }
    }
    let result = f();
    if word.swap(UNLOCKED, Release) == CONTENDED {
        wake_word(word.as_ptr(), 1);
    }
    result
}

// Linux syscall numbers for x86-64 and the generic ABI, respectively.
macro_rules! numbers {
    ($($name:ident: $x86:literal, $generic:literal;)*) => {
        $(pub const $name: i64 = if X86 { $x86 } else { $generic };)*
    };
}
numbers! {
    FLOCK: 73, 32; RENAMEAT: 264, 38; MKDIRAT: 258, 34;
    PPOLL: 271, 73; SENDTO: 44, 206;
    OPENAT: 257, 56; FSTATAT: 262, 79; FSTAT: 5, 80;
    CLOSE: 3, 57; WRITE: 1, 64; FCNTL: 72, 25; IOCTL: 16, 29;
    READ: 0, 63; READLINKAT: 267, 78; FTRUNCATE: 77, 46; LSEEK: 8, 62;
    GETDENTS64: 217, 61; GETRANDOM: 318, 278; FCHMOD: 91, 52; UNLINKAT: 263, 35;
}
pub(super) const AT_FDCWD: i64 = -100;
pub(super) const CLOEXEC: i32 = 0o2000000;
const ARM64: bool = cfg!(target_arch = "aarch64");
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) const DIRECTORY: i64 = if ARM64 { 0o40000 } else { 0o200000 };
pub(super) const NOFOLLOW: i64 = if ARM64 { 0o100000 } else { 0o400000 };

#[repr(C)]
#[derive(Default)]
pub(super) struct Stat(pub(super) [u64; 18]);
impl Stat {
    pub fn kind(&self) -> u32 {
        let mode = if cfg!(target_os = "macos") {
            self.0[0] >> 32
        } else {
            self.0[if X86 { 3 } else { 2 }]
        };
        mode as u32 & 0o170000
    }
    pub fn size(&self) -> usize {
        self.0[if cfg!(target_os = "macos") { 12 } else { 6 }] as usize
    }
    pub fn same(&self, other: &Self) -> bool {
        let mask = if cfg!(target_os = "macos") {
            u32::MAX as u64
        } else {
            u64::MAX
        };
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
    ($($op:ident($($arg:ident: $ty:ty),*) => $args:expr;)*) => {
        #[cfg_attr(not(any(test, feature = "context", feature = "notifier")), allow(dead_code))]
        pub(super) enum Io<'a> { $($op($($ty),*)),* }
        #[inline]
        pub(super) fn io(op: Io<'_>) -> i64 {
            let [nr, a, b, c, d] = match op { $(Io::$op($($arg),*) => $args),* };
            // SAFETY: all paths are terminated, output buffers are exclusive
            // and the kernel consumes these borrows synchronously.
            unsafe { raw(nr, a, b, c, d, 0, 0) }
        }
    };
}
file_ops! {
    Open(p: &'a CStr, f: i64, m: i64) => [OPENAT, AT_FDCWD, p.as_ptr() as i64, f, m];
    Close(fd: i64) => [CLOSE, fd, 0, 0, 0];
    Stat(fd: i64, st: &'a mut Stat) => [FSTAT, fd, &raw mut *st as i64, 0, 0];
    StatAt(p: &'a CStr, st: &'a mut Stat, f: i64) => [FSTATAT, AT_FDCWD, p.as_ptr() as i64, &raw mut *st as i64, f];
    Read(fd: i64, s: &'a mut [u8]) => [READ, fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Link(p: &'a CStr, s: &'a mut [u8]) => [READLINKAT, AT_FDCWD, p.as_ptr() as i64, s.as_mut_ptr() as i64, s.len() as i64];
    Entries(fd: i64, s: &'a mut [u8]) => [GETDENTS64, fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Random(n: &'a mut u32) => [GETRANDOM, &raw mut *n as i64, 4, 0, 0];
    Write(fd: i64, s: &'a [u8]) => [WRITE, fd, s.as_ptr() as i64, s.len() as i64, 0];
    Send(fd: i64, s: &'a [u8]) => [SENDTO, fd, s.as_ptr() as i64, s.len() as i64, 0x4000 | 0x40]; // NOSIGNAL | DONTWAIT
    Mkdir(p: &'a CStr, m: i64) => [MKDIRAT, AT_FDCWD, p.as_ptr() as i64, m, 0];
    Unlink(fd: i64, p: &'a CStr, f: i64) => [UNLINKAT, fd, p.as_ptr() as i64, f, 0];
    Rename(p: &'a CStr, q: &'a CStr) => [RENAMEAT, AT_FDCWD, p.as_ptr() as i64, AT_FDCWD, q.as_ptr() as i64];
    Lock(fd: i64) => [FLOCK, fd, 2 | 4, 0, 0];
    Dup(fd: i64) => [FCNTL, fd, 1030, 3, 0];
    Truncate(fd: i64) => [FTRUNCATE, fd, 0, 0, 0];
    Rewind(fd: i64) => [LSEEK, fd, 0, 0, 0];
    ReadOnly(fd: i64) => [FCHMOD, fd, 0o400, 0, 0];
    Terminal(fd: i32, buf: &'a mut [u64; 8]) => [IOCTL, fd.into(), 0x5401, buf.as_mut_ptr() as i64, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => [PPOLL, &raw mut *p as i64, 1, t.as_mut_ptr() as i64, 0];
}
#[repr(C)]
pub(super) struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}
pub(super) struct Fd(pub i64);
#[cfg(any(test, feature = "context", feature = "notifier"))]
impl Fd {
    pub fn read(&self, buf: &mut [u8]) -> i64 {
        io(Io::Read(self.0, buf))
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
    let fd = io(Io::Open(path, flags | i64::from(CLOEXEC), mode));
    (fd >= 0).then(|| Fd(fd)).ok_or(fd)
}

#[forbid(unsafe_code)]
pub(super) fn join(buf: &mut [u8], parts: &[&[u8]]) -> Option<usize> {
    parts.iter().try_fold(0, |at, part| append(buf, at, part))
}

// Append to a NUL-terminated path, keeping the terminator even on errors.
#[forbid(unsafe_code)]
pub(super) fn append(buf: &mut [u8], at: usize, bytes: &[u8]) -> Option<usize> {
    let end = at.checked_add(bytes.len())?;
    *buf.get_mut(end)? = 0;
    buf.get_mut(at..end)?.copy_from_slice(bytes);
    Some(end)
}

// Darwin builds the standalone command-line consumers only. Keep their
// native file and console output when the Linux raw entry is unavailable.
#[cfg(target_os = "macos")]
pub(super) unsafe fn raw(n: i64, a: i64, b: i64, c: i64, d: i64, _e: i64, _f: i64) -> i64 {
    use super::Name;
    unsafe extern "C" {
        fn open(path: Name, flags: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, len: usize) -> isize;
        fn mkdir(path: Name, mode: u16) -> i32;
        fn rename(from: Name, to: Name) -> i32;
        fn flock(fd: i32, flags: i32) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
        fn fstat(fd: i32, st: *mut Stat) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "lstat$INODE64")]
        fn lstat(path: Name, st: *mut Stat) -> i32;
    }
    let rc = match n {
        // WRONLY | CREAT | APPEND | NONBLOCK | NOFOLLOW | CLOEXEC
        OPENAT if c & 0o2000 != 0 => {
            open(b as Name, 1 | 0x200 | 8 | 4 | 0x100 | 0x1000000, d as i32) as i64
        }
        CLOSE => close(a as i32) as i64,
        WRITE => write(a as i32, (b as *const u8).cast(), c as usize) as i64,
        MKDIRAT => mkdir(b as Name, c as u16) as i64,
        RENAMEAT => rename(b as Name, d as Name) as i64,
        FLOCK => flock(a as i32, b as i32) as i64,
        FSTAT => fstat(a as i32, b as *mut Stat) as i64,
        FSTATAT => lstat(b as Name, c as *mut Stat) as i64,
        _ => return -78,
    };
    if rc < 0 {
        -i64::from(*super::__errno_location())
    } else {
        rc
    }
}
#[cfg(all(
    target_os = "linux",
    any(test, feature = "notifier", feature = "context")
))]
mod linux {
    use super::X86;
    numbers! {
        GETPID: 39, 172; FUTEX: 202, 98; STATX: 332, 291; ACCESS: 269, 48;
        PERF_EVENT_OPEN: 298, 241; BPF: 321, 280; DUP: 32, 23; DUP3: 292, 24;
        MMAP: 9, 222; MUNMAP: 11, 215; PRLIMIT64: 302, 261; SETRLIMIT: 160, 164;
        EPOLL_CREATE1: 291, 20; EPOLL_CTL: 233, 21; EPOLL_PWAIT: 281, 22;
    }
    pub const ACCESS2: i64 = 439;
    pub const FILTER_PROBE: i64 = i64::from_le_bytes(*b"bpftime?");
}
#[cfg(all(
    target_os = "linux",
    any(test, feature = "notifier", feature = "context")
))]
pub(super) use linux::*;
