// SPDX-License-Identifier: MIT
use bpftime_runtime::*;
use core::ffi::{c_char, CStr};
#[cfg(target_os = "linux")]
use core::{ffi::c_void, ptr::null_mut};
#[cfg_attr(
    all(test, not(feature = "context")),
    allow(dead_code, reason = "server-only close and replacement handlers")
)]
mod local_epoll;
#[cfg_attr(
    test,
    allow(dead_code, unused_imports, reason = "preload-only test helpers")
)]
#[cfg_attr(
    target_os = "macos",
    allow(dead_code, reason = "Only standalone file operations are available")
)]
mod sys;
use sys::*;
#[cfg_attr(test, allow(dead_code, reason = "preload-only test helpers"))]
mod log_output;
pub use log_output::{bpftime_setup_cli_logging, message};

#[cfg(target_os = "linux")]
type Ptr = *mut c_void;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
#[allow(unsafe_code)]
unsafe extern "C" {
    safe fn getpid() -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut i32;
    #[cfg(target_os = "linux")]
    safe fn pthread_sigmask(how: i32, set: Option<&Mask>, old: Option<&mut Mask>) -> i32;
    #[cfg(target_os = "linux")]
    fn pselect(n: i32, r: Ptr, w: Ptr, e: Ptr, t: &[i64; 2], mask: Option<&Mask>) -> i32;
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn errno() -> i32 {
    unsafe { *__errno_location() }
}
#[cfg(target_os = "linux")]
fn failure() -> i32 {
    -errno().max(1)
}
#[allow(unsafe_code)]
fn posix(rc: i32) -> i32 {
    if rc < 0 {
        unsafe { *__errno_location() = rc.wrapping_neg() };
        return -1;
    }
    rc
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_epoll_create() -> i32 {
    // The allocator must see the local epoll slots before choosing a descriptor.
    let fd = unsafe {
        bpftime_epoll_hook(Some(local_epoll::is_epoll));
        bpftime_reserve_fd()
    };
    return_if!(fd < 0, posix(if fd == -ENOSPC { fd } else { -EINVAL }));
    if local_epoll::create(fd) < 0 {
        unsafe { bpftime_release_fd(fd) };
        return posix(-ENOSPC);
    }
    fd
}
#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, data, true))
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, derive(Default, Clone, Copy, PartialEq))]
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(packed))]
struct Event {
    events: u32,
    data: u64,
}

// The caller owns the signal guard and supplies space for max events.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
unsafe fn wait_masked(
    fd: i32,
    out: *mut Event,
    max: i32,
    timeout: i32,
    mask: Option<&Mask>,
) -> i32 {
    return_if!(timeout < -1 || max <= 0, -EINVAL);
    let owner = some_or_return!(local_epoll::owner(fd), -EBADF);
    return_if!(out.is_null(), -14);
    let now = || clock(1);
    let start = if timeout > 0 { now() } else { 0 };
    loop {
        let count = local_epoll::poll(owner, max, |i, data| unsafe {
            out.add(i).write(Event { events: 1, data })
        });
        return_if!(count != 0 || timeout == 0, count);
        if unsafe { pselect(0, null_mut(), null_mut(), null_mut(), &[0, 1_000_000], mask) } < 0 {
            return failure();
        }
        return_if!(
            timeout > 0 && now().wrapping_sub(start) >= timeout as u64 * 1_000_000,
            0
        );
    }
}

type Path = [u8; 4096];
type Name = *const c_char;
#[allow(unsafe_code)]
unsafe extern "C" {
    fn getenv(name: Name) -> Name;
    safe fn atexit(f: extern "C" fn()) -> i32;
}

// SAFETY: a non-null argument must remain a valid C string for the borrow.
#[allow(unsafe_code)]
unsafe fn optional_cstr<'a>(p: Name) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}
#[allow(unsafe_code)]
fn with_env<T>(key: &CStr, read: impl FnOnce(Option<&CStr>) -> T) -> T {
    // Borrow the environment string only for this callback, before any updates.
    let value = unsafe { optional_cstr(getenv(key.as_ptr())) };
    read(value)
}
fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    with_env(key, |s| {
        read(s.filter(|s| !s.is_empty()).map(CStr::to_bytes))
    })
}

#[cfg(target_os = "linux")]
type Mask = [u64; 16];
#[cfg(target_os = "linux")]
fn with_stop_mask(block: bool, f: impl FnOnce(Option<&Mask>) -> i32) -> i32 {
    // Block SIGINT and SIGTERM between scans. pselect temporarily restores
    // the original signal mask and reports a pending stop as EINTR.
    let mut stop = [0; 16];
    stop[0] = (1 << 1) | (1 << 14);
    let mut old = [0; 16];
    return_if!(
        !block || pthread_sigmask(0, Some(&stop), Some(&mut old)) != 0,
        f(None)
    );
    let rc = f(Some(&old));
    pthread_sigmask(2, Some(&old), None);
    rc
}
#[cfg(target_os = "linux")]
#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_epoll_wait(fd: i32, out: *mut Event, max: i32, timeout: i32) -> i32 {
    with_stop_mask(timeout != 0, |mask| {
        posix(unsafe { wait_masked(fd, out, max, timeout, mask) })
    })
}
