// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
use core::{
    mem::zeroed,
    ptr::{copy_nonoverlapping, null},
    sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering::*},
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

// Cache only successful resolutions. This macro accepts an identifier,
// so the generated string cannot contain an interior NUL.
macro_rules! address {
    ($name:ident) => {{
        static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
        let mut p = SLOT.load(Acquire);
        if p.is_null() {
            let name = concat!(stringify!($name), "\0");
            // Both names are terminated and NEXT denotes the next loaded object.
            unsafe {
                p = dlsym(NEXT, name.as_ptr().cast());
                if p.is_null() && stringify!($name) == "fopen" {
                    p = dlsym(NEXT, c"fopen64".as_ptr());
                }
            }
            SLOT.store(p, Release);
        }
        p
    }};
}
#[cfg(any(feature = "llvm-aot", feature = "verifier"))]
mod backend;
macro_rules! original_call {
    ($p:expr, ($($arg:ident: $ty:ty),*) -> $ret:ty, $fail:expr) => {
        match symbol!($p, ($($ty),*) -> $ret) {
            Some(call) => call($($arg),*),
            None => { posix(-ENOSYS); $fail }
        }
    };
}
pub(super) mod hooks;
macro_rules! originals {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr;)*) => {
        $(mod $name {
            use super::*;
            pub(super) fn address() -> Ptr { address!($name) }
            pub(super) unsafe fn call($($arg: $ty),*) -> $ret {
                unsafe { original_call!(address(), ($($arg: $ty),*) -> $ret, $fail) }
            }
        })*
        fn resolve_all() -> bool {
            true $(&& !$name::address().is_null())*
        }
    };
}
originals! {
    syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 = -1;
    close(fd: i32) -> i32 = -1;
    mmap(a: Ptr, n: usize, p: i32, f: i32, fd: i32, off: i64) -> Ptr = MAP_FAILED;
    munmap(a: Ptr, n: usize) -> i32 = -1;
    ioctl(fd: i32, cmd: u64, data: u64) -> i32 = -1;
    epoll_wait(fd: i32, ev: *mut Event, n: i32, t: i32) -> i32 = -1;
    epoll_ctl(ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = -1;
    epoll_create1(flags: i32) -> i32 = -1;
    open(path: Name, flags: i32, mode: u32) -> i32 = -1;
    openat(fd: i32, path: Name, flags: i32, mode: u32) -> i32 = -1;
    fopen(path: Name, mode: Name) -> Ptr = null_mut();
}
unsafe fn original(n: i64, [a, b, c, d, e, f]: [i64; 6]) -> i64 {
    native(unsafe { syscall::call(n, a, b, c, d, e, f) })
}

extern "C" fn disable() {
    STATE.store(-1, Release);
    perf::finish();
}
fn init() -> bool {
    init_once(&STATE, starting, || {
        let _guard = starting_guard();
        return_if!(!resolve_all() || atexit(disable) != 0, false);
        unsafe { unsetenv(c"LD_PRELOAD".as_ptr()) };
        KERNEL.store(utils::with_kernel(), Relaxed);
        log_output::setup_from_env(false);
        let epoll = local_epoll::is_epoll;
        unsafe { bpftime_fd_hooks(Some(fd::reserve), Some(fd::release), Some(epoll)) };
        true
    })
}
/// # Safety
/// The caller must hold the lifecycle lock for exclusive access to the startup configuration.
pub(super) unsafe fn configure() {
    let config = unsafe { &mut *bpftime_config() };
    apply_config(config);
    config.external_btf = utils::with_kernel() || env(c"BPFTIME_BTF_PATH", |path| path.is_some());
}
// Recursive startup bypasses emulation on the initializing thread.
static STARTER: AtomicPtr<ThreadState> = AtomicPtr::new(null_mut());
fn starting() -> bool {
    let owner = STARTER.load(Acquire);
    !owner.is_null() && owner == helper_tls()
}
pub(super) fn starting_guard() -> impl Drop {
    struct Starting;
    impl Drop for Starting {
        fn drop(&mut self) {
            STARTER.store(null_mut(), Release)
        }
    }
    STARTER.store(helper_tls(), Release);
    Starting
}
pub(super) fn active() -> bool {
    return_if!(starting() || !init(), false);
    return_if!(utils::bpftime_start_up() == 0, true);
    disable();
    false
}
// A zero-size request must still pass a null pointer to the VM.
fn buffer(len: usize) -> Result<Option<MappedRegion>, i32> {
    (len != 0).then(|| MappedRegion::writable(len)).transpose()
}

#[cfg(all(test, native_tests))]
pub(crate) mod tests;
