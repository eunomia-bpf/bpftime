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
    fn getenv(name: Name) -> Name;
    fn unsetenv(key: Name) -> i32;
}
// A non-null argument must remain a valid C string for the borrow.
pub(super) unsafe fn optional_cstr<'a>(p: Name) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}
fn with_env<T>(key: &CStr, read: impl FnOnce(Option<&CStr>) -> T) -> T {
    // Borrow the environment string only for this callback, before any updates.
    read(unsafe { optional_cstr(getenv(key.as_ptr())) })
}
pub(super) const NEXT: Ptr = (-1isize) as Ptr;
const EFAULT: i32 = 14;
const ENOENT: i32 = 2;
const EEXIST: i32 = 17;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const MAP_FAILED: Ptr = (-1isize) as Ptr;
static STATE: AtomicI32 = AtomicI32::new(0);
static KERNEL: AtomicBool = AtomicBool::new(false);
static CONTROL: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
// The caller supplies readable ABI bytes and a zeroed, plain-data destination.
// Short inputs keep their zero tail. The source need not be aligned.
unsafe fn copy_attr<T>(p: Ptr, n: usize, dst: &mut T) -> usize {
    let len = n.min(size_of::<T>());
    if len != 0 {
        unsafe { copy_nonoverlapping(p, core::ptr::from_mut(dst).cast(), len) };
    }
    len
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
            // SAFETY: both names are terminated, and RTLD_NEXT is valid.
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
pub(super) mod hooks;
macro_rules! originals {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr;)*) => {
        $(mod $name {
            use super::*;
            pub(super) fn address() -> Ptr { address!($name) }
            pub(super) unsafe fn call($($arg: $ty),*) -> $ret {
                match unsafe { symbol!(address(), ($($ty),*) -> $ret) } {
                    Some(call) => unsafe { call($($arg),*) },
                    None => { posix(-ENOSYS); $fail }
                }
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
    STATE.store(-1, Release)
}
fn init() -> bool {
    init_once(&STATE, starting, || {
        let _guard = Starting::enter();
        return_if!(!resolve_all() || atexit(disable) != 0, false);
        // RTLD_DEFAULT is null on Linux.
        CONTROL.store(
            unsafe { dlsym(null_mut(), c"bpftime_agent_control".as_ptr()) },
            Release,
        );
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
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 4",
    ".globl bpftime_syscall_starting",
    ".hidden bpftime_syscall_starting",
    ".type bpftime_syscall_starting,%tls_object",
    "bpftime_syscall_starting: .zero 4",
    ".popsection"
);
// Recursive startup bypasses emulation on the initializing thread.
fn starting_depth() -> &'static core::sync::atomic::AtomicU32 {
    // SAFETY: the per-thread TLS slot holds an aligned AtomicU32.
    unsafe {
        &*bpftime_attach_common::tls!("bpftime_syscall_starting", core::sync::atomic::AtomicU32)
    }
}
// High bit marks a seccomp notification worker; low 31 bits nest startup depth.
#[cfg_attr(
    not(all(
        feature = "notifier",
        any(all(not(test), feature = "preload"), all(test, native_tests)),
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
const WORKER_BIT: u32 = 1 << 31;
fn starting() -> bool {
    (starting_depth().load(Relaxed) & !WORKER_BIT) != 0
}
pub(super) struct Starting(bool);
impl Starting {
    pub(super) fn enter() -> Self {
        starting_depth().fetch_add(1, Relaxed);
        Self(false)
    }
    #[cfg(all(
        feature = "notifier",
        any(all(not(test), feature = "preload"), all(test, native_tests)),
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn worker() -> Self {
        starting_depth().fetch_or(WORKER_BIT, Relaxed);
        Self(true)
    }
}
impl Drop for Starting {
    fn drop(&mut self) {
        if self.0 {
            starting_depth().fetch_and(!WORKER_BIT, Relaxed);
        } else {
            starting_depth().fetch_sub(1, Relaxed);
        }
    }
}
pub(super) fn notify_local_agent() {
    #[cfg(all(
        feature = "notifier",
        any(all(not(test), feature = "preload"), all(test, native_tests)),
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    return_if!((starting_depth().load(Relaxed) & WORKER_BIT) != 0);
    return_if!(kernel());
    let p = CONTROL.load(Acquire);
    return_if!(p.is_null());
    let _guard = Starting::enter();
    let control: unsafe extern "C" fn(Name) = unsafe { core::mem::transmute(p) };
    unsafe { control(null()) };
}
pub(super) fn active() -> bool {
    return_if!(starting() || !init(), false);
    let rc = utils::bpftime_start_up();
    if rc < 0 {
        disable()
    }
    rc == 0
}
// Temporary private storage for variable-sized kernel ABI buffers. Never
// re-enter the interposed mmap or munmap through these calls.
struct Buffer(Ptr, usize);
impl Buffer {
    fn new(len: usize) -> Result<Self, i32> {
        return_if!(len == 0, Ok(Self(null_mut(), 0)));
        let addr = unsafe { mmap::call(null_mut(), len, 3, 0x22, -1, 0) };
        return_if!(addr == MAP_FAILED || addr.is_null(), Err(-ENOMEM));
        Ok(Self(addr, len))
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        return_if!(self.1 == 0);
        unsafe { munmap::call(self.0, self.1) };
    }
}

#[cfg(all(test, native_tests))]
pub(crate) mod tests;
