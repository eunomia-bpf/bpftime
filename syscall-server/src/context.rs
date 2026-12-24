// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
use core::{
    mem::zeroed,
    ptr::{copy_nonoverlapping, null},
    sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicUsize, Ordering::*},
};
// Preserve negative kernel error codes at the raw dispatch boundary.
macro_rules! or_return {
    ($result:expr) => {
        match $result {
            Ok(v) => v,
            Err(e) => return e,
        }
    };
}
// Keep the kernel field order and C alignment for every syscall attribute.
macro_rules! syscall_attrs {
    ($($vis:vis $name:ident { $($fields:tt)* })*) => {$(
        #[repr(C)]
        #[derive(Default)]
        $vis struct $name { $($fields)* }
    )*};
}
pub(super) mod bpf;
pub(super) mod fd;
mod perf;

unsafe extern "C" {
    pub(super) fn dlsym(handle: Ptr, name: Name) -> Ptr;
    fn unsetenv(key: Name) -> i32;
    safe fn pthread_self() -> usize;
}
// A non-null argument must remain a valid C string for the borrow.
pub(super) unsafe fn optional_cstr<'a>(p: Name) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}
pub(super) const NEXT: Ptr = (-1isize) as Ptr;
const EFAULT: i32 = 14;
#[cfg(all(test, native_tests))]
use bpftime_attach_common::linux::ENOMEM;
use bpftime_attach_common::linux::{MappedRegion, EEXIST, ENOENT};
const ENOSYS: i32 = 38;
const MAP_FAILED: Ptr = (-1isize) as Ptr;
// init_once uses 0 for idle, -pid for setup, 1 for disabled and 2 for ready.
static STATE: AtomicI32 = AtomicI32::new(0);
static KERNEL: AtomicBool = AtomicBool::new(false);
// The caller supplies readable ABI bytes and a zeroed, plain-data destination.
// Short inputs keep their zero tail. The source need not be aligned.
unsafe fn copy_attr<T>(p: Ptr, n: usize, dst: &mut T) {
    let len = n.min(size_of::<T>());
    return_if!(len == 0);
    unsafe { copy_nonoverlapping(p, core::ptr::from_mut(dst).cast(), len) };
}
fn kernel() -> bool {
    KERNEL.load(Relaxed)
}

fn native<T: From<i32> + PartialEq>(rc: T) -> T {
    return_if!(rc == (-1).into(), failure().into());
    rc
}
#[cfg(any(all(not(test), feature = "preload"), all(test, native_tests)))]
fn edge(rc: i64) -> i64 {
    return_if!((-4095..0).contains(&rc), posix(rc as i32) as i64);
    rc
}

#[cfg(any(feature = "llvm-aot", feature = "verifier"))]
mod backend;

// Each libc symbol has one typed call path, whether pre-resolved or lazy.
macro_rules! original {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr) => {
        pub(in crate::context) mod $name {
            use super::*;
            pub(in crate::context) fn address() -> Ptr {
                static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
                let p = SLOT.load(Acquire);
                return_if!(!p.is_null(), p);
                // Each identifier expands to one NUL-terminated name for RTLD_NEXT.
                let name = concat!(stringify!($name), "\0");
                let mut p = unsafe { dlsym(NEXT, name.as_ptr().cast()) };
                if p.is_null() && stringify!($name) == "fopen" {
                    p = unsafe { dlsym(NEXT, c"fopen64".as_ptr()) };
                }
                SLOT.store(p, Release);
                p
            }
            pub(in crate::context) unsafe fn call($($arg: $ty),*) -> $ret {
                match unsafe { symbol!(address(), ($($ty),*) -> $ret) } {
                    Some(call) => unsafe { call($($arg),*) },
                    None => { posix(-ENOSYS); $fail }
                }
            }
        }
    };
}
pub(super) mod hooks;
use hooks::*;
unsafe fn original(n: i64, [a, b, c, d, e, f]: [i64; 6]) -> i64 {
    native(unsafe { syscall::call(n, a, b, c, d, e, f) })
}

static OWNER: AtomicI32 = AtomicI32::new(-1);

extern "C" fn disable() {
    STATE.store(1, Release);
    #[cfg(linux_sampler)]
    perf::SAMPLER.finish();
    // Remove the PID even if exit interrupts a poll. Unlinking the name
    // leaves the existing mapping valid until the process is gone.
    let pid = OWNER.swap(-1, AcqRel);
    if pid == getpid() {
        log_output::drain(true);
        leave_shm(pid, true);
    }
}

// Both setup phases bypass recursive calls on the initializing thread.
fn start(state: &AtomicI32, setup: impl FnOnce() -> bool) -> bool {
    // Use the native thread identity even when no helper slot is available.
    static STARTER: AtomicUsize = AtomicUsize::new(0);
    let recursive = || STARTER.load(Acquire) == pthread_self();
    init_once(state, recursive, || {
        STARTER.store(pthread_self(), Release);
        let ready = setup();
        STARTER.store(0, Release);
        ready
    })
}

fn init() -> bool {
    start(&STATE, || {
        return_if!(!hooks::resolve_all() || atexit(disable) != 0, false);
        unsafe { unsetenv(c"LD_PRELOAD".as_ptr()) };
        KERNEL.store(utils::with_kernel(), Relaxed);
        log_output::setup_from_env(false);
        let epoll = local_epoll::is_epoll;
        unsafe { bpftime_fd_hooks(Some(fd::reserve), Some(fd::release), Some(epoll)) };
        true
    })
}

pub(super) fn active() -> bool {
    static SHM: AtomicI32 = AtomicI32::new(0);
    let open = || {
        return_if!(STATE.load(Acquire) != 2, false);
        // Startup diagnostics belong to this process even if opening SHM fails.
        let pid = getpid();
        OWNER.store(pid, Release);
        return_if!(utils::initialize(pid).is_some(), true);
        disable();
        false
    };
    return_if!(!init() || !start(&SHM, open), false);
    if log_output::ENABLED.load(Acquire) && getpid() == OWNER.load(Acquire) {
        log_output::drain(false)
    }
    true
}

// A zero-size request must still pass a null pointer to the VM.
fn buffer(len: usize) -> Result<Option<MappedRegion>, i32> {
    (len != 0).then(|| MappedRegion::writable(len)).transpose()
}

#[cfg(all(test, native_tests))]
pub(crate) mod tests;
