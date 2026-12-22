// SPDX-License-Identifier: MIT
#![no_std]

#[cfg(test)]
extern crate std;

use core::ffi::{c_char, c_void, CStr};
use core::ptr::null_mut;
#[cfg(all(feature = "context", target_os = "linux"))]
mod context;
mod local_epoll;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod maps;
mod sys;
use sys::*;
#[cfg(all(target_os = "linux", any(feature = "context", test)))]
mod btf;
mod log_output;
#[cfg(all(
    feature = "preload",
    not(test),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod rootless_agent;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod rootless_map_files;
#[cfg(all(
    feature = "notifier",
    any(not(test), native_tests),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod seccomp_notifier;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod utils;

type Ptr = *mut c_void;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
unsafe extern "C" {
    safe fn bpftime_capacity() -> usize;
    safe fn bpftime_generation() -> u64;
    safe fn bpftime_handler(fd: i32, kind: i32) -> Ptr;
    safe fn bpftime_map_storage(fd: i32) -> Ptr;
    safe fn bpftime_is_ringbuf_map(fd: i32) -> i32;
    safe fn bpftime_perf_data(fd: i32) -> Ptr;
    #[cfg(target_os = "linux")]
    safe fn bpftime_ready(fd: i32) -> bool;
    safe fn bpftime_epoll_hook(f: extern "C" fn(i32) -> i32);
    safe fn bpftime_reserve_fd() -> i32;
    safe fn bpftime_release_fd(fd: i32);
    #[cfg(target_os = "linux")]
    safe fn bpftime_rs_clock(id: i32) -> u64;
    safe fn getpid() -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut i32;
    #[cfg(target_os = "linux")]
    fn pselect(n: i32, r: Ptr, w: Ptr, e: Ptr, t: *const [i64; 2], mask: *const c_void) -> i32;
    fn __bpftime_nostd_panic_forbidden() -> !;
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { __bpftime_nostd_panic_forbidden() }
}

fn posix(rc: i32) -> i32 {
    if rc < 0 {
        unsafe { *__errno_location() = rc.wrapping_neg() };
        return -1;
    }
    rc
}

#[no_mangle]
extern "C" fn bpftime_epoll_create_at(fd: i32) -> i32 {
    posix(local_epoll::create(fd))
}
#[no_mangle]
extern "C" fn bpftime_epoll_create() -> i32 {
    bpftime_epoll_hook(bpftime_is_epoll_handler);
    let fd = bpftime_reserve_fd();
    if fd < 0 {
        return posix(if fd == -ENOSPC { fd } else { -EINVAL });
    }
    if local_epoll::create(fd) < 0 {
        bpftime_release_fd(fd);
        return posix(-ENOSPC);
    }
    fd
}
#[no_mangle]
extern "C" fn bpftime_is_epoll_handler(fd: i32) -> i32 {
    local_epoll::owner(fd).is_some().into()
}
#[no_mangle]
extern "C" fn bpftime_local_epoll_close(fd: i32) -> bool {
    local_epoll::close(fd)
}
#[no_mangle]
extern "C" fn bpftime_local_epoll_on_fd_close(fd: i32) {
    local_epoll::on_close(fd)
}
#[no_mangle]
extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, data, true))
}
#[no_mangle]
extern "C" fn bpftime_add_software_perf_event_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, data, false))
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(packed))]
struct Event {
    events: u32,
    data: u64,
}

// The caller owns the signal guard and supplies space for max events.
#[cfg(target_os = "linux")]
unsafe fn wait_masked(
    fd: i32,
    out: *mut Event,
    max: i32,
    timeout: i32,
    mask: *const c_void,
) -> i32 {
    if timeout < -1 || max <= 0 {
        return -EINVAL;
    }
    let Some(owner) = local_epoll::owner(fd) else {
        return -EBADF;
    };
    if out.is_null() {
        return -14;
    }
    let now = || bpftime_rs_clock(1);
    let start = if timeout > 0 { now() } else { 0 };
    loop {
        let count = local_epoll::poll(owner, max, |i, data| {
            out.add(i).write(Event { events: 1, data })
        });
        if count != 0 || timeout == 0 {
            return count;
        }
        if pselect(0, null_mut(), null_mut(), null_mut(), &[0, 1_000_000], mask) < 0 {
            return -(*__errno_location()).max(1);
        }
        if timeout > 0 && now().wrapping_sub(start) >= timeout as u64 * 1_000_000 {
            return 0;
        }
    }
}

type Path = [u8; 4096];
type Name = *const c_char;
unsafe extern "C" {
    fn getenv(name: Name) -> Name;
    safe fn atexit(f: extern "C" fn()) -> i32;
    #[cfg(any(test, feature = "context", feature = "notifier"))]
    safe fn bpftime_global_shm_is_initialized() -> bool;
}

// Environment pointers are borrowed only for the immediate operation.
fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    let value = unsafe {
        let p = getenv(key.as_ptr());
        (!p.is_null() && *p != 0).then(|| CStr::from_ptr(p).to_bytes())
    };
    read(value)
}

#[cfg(target_os = "linux")]
type Mask = [u64; 16];
#[cfg(target_os = "linux")]
unsafe fn with_stop_mask(block: bool, f: impl FnOnce(Ptr) -> i32) -> i32 {
    unsafe extern "C" {
        fn pthread_sigmask(how: i32, set: *const Mask, old: *mut Mask) -> i32;
    }
    // Block SIGINT and SIGTERM between scans. pselect temporarily restores
    // the original signal mask and reports a pending stop as EINTR.
    let mut stop = [0; 16];
    stop[0] = (1 << 1) | (1 << 14);
    let mut old = [0; 16];
    if !block || pthread_sigmask(0, &stop, &mut old) != 0 {
        return f(null_mut());
    }
    let rc = f((&raw mut old).cast());
    pthread_sigmask(2, &old, null_mut());
    rc
}
#[cfg(target_os = "linux")]
#[no_mangle]
unsafe extern "C" fn bpftime_epoll_wait(fd: i32, out: *mut Event, max: i32, timeout: i32) -> i32 {
    with_stop_mask(timeout != 0, |mask| {
        posix(wait_masked(fd, out, max, timeout, mask))
    })
}
