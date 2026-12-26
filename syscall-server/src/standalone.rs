// SPDX-License-Identifier: MIT
use bpftime_runtime::*;
use core::ffi::CStr;
use core::{ffi::c_void, mem::MaybeUninit, ptr::null_mut};
#[cfg_attr(all(test, not(feature = "context")), allow(dead_code))]
mod local_epoll;
#[cfg_attr(test, allow(dead_code, unused_imports))]
#[cfg_attr(target_os = "macos", allow(dead_code))]
mod sys;
use sys::*;
#[cfg_attr(test, allow(dead_code, reason = "preload-only test helpers"))]
mod log_output;
pub use log_output::{bpftime_setup_cli_logging, message};
pub type LogFile = log_output::Output<0>;

type Ptr = *mut c_void;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
#[allow(unsafe_code)]
unsafe extern "C" {
    safe fn getpid() -> i32;
    safe fn atexit(f: extern "C" fn()) -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut i32;
    #[cfg(target_os = "linux")]
    safe fn pthread_sigmask(how: i32, set: Option<&Mask>, old: Option<&mut Mask>) -> i32;
    #[cfg(target_os = "linux")]
    fn pselect(n: i32, r: Ptr, w: Ptr, e: Ptr, t: &[i64; 2], mask: Option<&Mask>) -> i32;
}

#[cfg(target_os = "linux")]
fn native<T: From<i32> + PartialEq>(rc: T) -> T {
    return_if!(rc == (-1).into(), (-host_errno().max(1)).into());
    rc
}
#[allow(unsafe_code)]
fn posix(rc: i32) -> i32 {
    return_if!(rc >= 0, rc);
    unsafe { *__errno_location() = rc.wrapping_neg() };
    -1
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_epoll_create() -> i32 {
    // The allocator must see the local epoll slots before choosing a descriptor.
    unsafe { bpftime_epoll_hook(Some(local_epoll::is_epoll)) };
    let fd = bpftime_reserve_fd();
    return_if!(fd < 0, posix(if fd == -ENOSPC { fd } else { -EINVAL }));
    return_if!(local_epoll::create(fd) >= 0, fd);
    unsafe { bpftime_release_fd(fd) };
    posix(-ENOSPC)
}
#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, || data, true))
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, derive(Default, Clone, Copy, PartialEq))]
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(packed))]
struct Event {
    events: u32,
    data: u64,
}

type Path = [u8; 4096];
fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    bpftime_runtime::env(key, |v| read(v.filter(|s| !s.is_empty())))
}

#[cfg(target_os = "linux")]
type Mask = [u64; 16];
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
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
#[allow(unsafe_code)]
unsafe fn wait_local(ep: u64, out: *mut Event, max: i32, ms: i32, host: impl Fn() -> i32) -> i32 {
    return_if!(max <= 0, -EINVAL);
    return_if!(out.is_null(), -14);
    let slots = unsafe { core::slice::from_raw_parts_mut(out.cast(), max as usize) };
    wait_events(ep, slots, ms, host)
}
/// # Safety
/// `out` must be writable for `max` `Event` elements when `max > 0`.
#[cfg(target_os = "linux")]
#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_epoll_wait(fd: i32, out: *mut Event, max: i32, timeout: i32) -> i32 {
    return_if!(timeout < -1 || max <= 0, posix(-EINVAL));
    let ep = some_or_return!(local_epoll::owner(fd), posix(-EBADF));
    posix(unsafe { wait_local(ep, out, max, timeout, || 0) })
}
