// SPDX-License-Identifier: MIT
use super::{CStr, Path, EINVAL};

#[cfg(not(target_os = "macos"))]
unsafe extern "C" {
    #[cfg_attr(any(not(test), native_tests), link_name = "bpftime_perf_event_raw")]
    #[cfg_attr(all(test, not(native_tests)), link_name = "syscall")]
    pub(super) fn raw(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64;
}
pub(super) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(all(
    target_os = "linux",
    any(test, feature = "context", feature = "notifier")
))]
const FUTEX: i64 = if X86 { 202 } else { 98 };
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
    #[cfg(target_os = "linux")]
    unsafe {
        const FUTEX_WAIT_PRIVATE: i64 = 128;
        let val = i64::from(expected);
        raw(FUTEX, word as i64, FUTEX_WAIT_PRIVATE, val, 0, 0, 0);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        __ulock_wait(UL_COMPARE_AND_WAIT, word, expected.into(), 0);
    }
}

#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) fn wake_word(word: *mut u32, count: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        const FUTEX_WAKE_PRIVATE: i64 = 129;
        let val = i64::from(count);
        raw(FUTEX, word as i64, FUTEX_WAKE_PRIVATE, val, 0, 0, 0);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        const ULF_WAKE_ALL: u32 = 0x100;
        let flags = if count == 1 { 0 } else { ULF_WAKE_ALL };
        __ulock_wake(UL_COMPARE_AND_WAIT | flags, word, 0);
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
    if current == 1 && recursive() {
        return false;
    }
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

// Process-local mutex. Preserve the contended state on the slow path
// so each owner wakes another sleeper even if a new caller acquired first.
#[cfg(all(target_os = "linux", any(feature = "context", feature = "notifier")))]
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

pub(super) const FLOCK: i64 = if X86 { 73 } else { 32 };
pub(super) const RENAMEAT: i64 = if X86 { 264 } else { 38 };
pub(super) const OPENAT: i64 = if X86 { 257 } else { 56 };
pub(super) const FSTATAT: i64 = if X86 { 262 } else { 79 };
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) const READ: i64 = if X86 { 0 } else { 63 };
pub(super) const CLOSE: i64 = if X86 { 3 } else { 57 };
pub(super) const AT_FDCWD: i64 = -100;
pub(super) const CLOEXEC: i32 = 0o2000000;
pub(super) const WRITE: i64 = if X86 { 1 } else { 64 };
pub(super) const FSTAT: i64 = if X86 { 5 } else { 80 };
pub(super) const FCNTL: i64 = if X86 { 72 } else { 25 };
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) const READLINKAT: i64 = if X86 { 267 } else { 78 };
pub(super) const IOCTL: i64 = if X86 { 16 } else { 29 };
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) const DIRECTORY: i64 = if cfg!(target_arch = "aarch64") {
    0o40000
} else {
    0o200000
};
pub(super) const NOFOLLOW: i64 = if cfg!(target_arch = "aarch64") {
    0o100000
} else {
    0o400000
};
pub(super) const MKDIRAT: i64 = if X86 { 258 } else { 34 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const STATX: i64 = if X86 { 332 } else { 291 };

#[repr(C)]
#[derive(Default)]
pub(super) struct Stat([u64; 18]);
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
        (unsafe { raw(FSTAT, fd, &raw mut s as i64, 0, 0, 0, 0) } == 0).then_some(s)
    }
    pub fn path(name: i64, flags: i64) -> Option<Self> {
        let mut s = Self::default();
        (unsafe { raw(FSTATAT, AT_FDCWD, name, &raw mut s as i64, flags, 0, 0) } == 0).then_some(s)
    }
}
pub(super) struct Fd(pub i64);
impl Drop for Fd {
    fn drop(&mut self) {
        unsafe {
            raw(CLOSE, self.0, 0, 0, 0, 0, 0);
        }
    }
}
pub(super) fn open(path: &Path, flags: i64, mode: i64) -> Result<Fd, i64> {
    let name = CStr::from_bytes_until_nul(path).map_err(|_| -i64::from(EINVAL))?;
    open_cstr(name, flags, mode)
}
pub(super) fn open_cstr(path: &CStr, flags: i64, mode: i64) -> Result<Fd, i64> {
    let path = path.as_ptr() as i64;
    let flags = flags | i64::from(CLOEXEC);
    let fd = unsafe { raw(OPENAT, AT_FDCWD, path, flags, mode, 0, 0) };
    if fd < 0 {
        Err(fd)
    } else {
        Ok(Fd(fd))
    }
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
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const PERF_EVENT_OPEN: i64 = if X86 { 298 } else { 241 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const MMAP: i64 = if X86 { 9 } else { 222 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const MUNMAP: i64 = if X86 { 11 } else { 215 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const DUP3: i64 = if X86 { 292 } else { 24 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const EPOLL_CREATE1: i64 = if X86 { 291 } else { 20 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const EPOLL_CTL: i64 = if X86 { 233 } else { 21 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const PRLIMIT64: i64 = if X86 { 302 } else { 261 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const SETRLIMIT: i64 = if X86 { 160 } else { 164 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const BPF: i64 = if X86 { 321 } else { 280 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const ACCESS: i64 = if X86 { 269 } else { 48 };
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const ACCESS2: i64 = 439;
#[cfg(all(target_os = "linux", any(feature = "notifier", feature = "context")))]
pub(super) const EPOLL_PWAIT: i64 = if X86 { 281 } else { 22 };
