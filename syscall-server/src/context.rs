// SPDX-License-Identifier: MIT
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use bpftime_perf_event::{
    bpftime_perf_event_drop, bpftime_perf_event_new, bpftime_perf_event_poll,
};
use core::{
    mem::{transmute, zeroed},
    ptr::{copy_nonoverlapping, null},
    sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, Ordering::*},
};
#[cfg(any(feature = "llvm-aot", feature = "verifier"))]
mod backend;
// Preserve negative kernel error codes at the raw dispatch boundary.
macro_rules! or_return {
    ($result:expr) => {
        match $result {
            Ok(v) => v,
            Err(e) => return e,
        }
    };
}
pub(super) mod bpf;
mod fd;
mod perf;

unsafe extern "C" {
    pub(super) fn dlsym(handle: Ptr, name: Name) -> Ptr;
    fn unsetenv(key: Name) -> i32;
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
// The caller supplies readable ABI bytes and a zeroed, plain-data destination.
// Short inputs keep their zero tail. The source need not be aligned.
unsafe fn copy_attr<T>(p: Ptr, n: usize, dst: &mut T) -> usize {
    let len = n.min(size_of::<T>());
    if len != 0 {
        copy_nonoverlapping(p, core::ptr::from_mut(dst).cast(), len);
    }
    len
}
fn kernel() -> bool {
    KERNEL.load(Relaxed)
}

fn native<T: From<i32> + PartialEq>(rc: T) -> T {
    if rc == (-1).into() {
        failure().into()
    } else {
        rc
    }
}
#[cfg(any(not(test), native_tests))]
fn edge(rc: i64) -> i64 {
    if (-4095..0).contains(&rc) {
        posix(rc as i32) as i64
    } else {
        rc
    }
}

// Cache only successful resolutions. Calls during initialization or late
// teardown still use the next libc definition, without touching shared state.
macro_rules! address {
    ($name:ident) => {{
        static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
        let mut p = SLOT.load(Acquire);
        if p.is_null() {
            let name = concat!(stringify!($name), "\0");
            p = unsafe { dlsym(NEXT, name.as_ptr().cast()) };
            if p.is_null() && stringify!($name) == "fopen" {
                p = unsafe { dlsym(NEXT, c"fopen64".as_ptr()) };
            }
            SLOT.store(p, Release);
        }
        p
    }};
}
pub(super) mod hooks;
macro_rules! originals {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr;)*) => {
        $(mod $name {
            use super::*;
            pub(super) fn address() -> Ptr { address!($name) }
            pub(super) unsafe fn call($($arg: $ty),*) -> $ret {
                let p = address();
                if p.is_null() {
                    posix(-ENOSYS);
                    return $fail;
                }
                transmute::<Ptr, unsafe extern "C" fn($($ty),*) -> $ret>(p)($($arg),*)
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
    native(syscall::call(n, a, b, c, d, e, f))
}

extern "C" fn disable() {
    STATE.store(-1, Release)
}
fn init() -> bool {
    init_once(&STATE, starting, || {
        let _guard = Starting::enter();
        if !resolve_all() || atexit(disable) != 0 {
            return false;
        }
        unsafe { unsetenv(c"LD_PRELOAD".as_ptr()) };
        KERNEL.store(utils::present(c"BPFTIME_RUN_WITH_KERNEL"), Relaxed);
        log_output::setup_from_env(false);
        let epoll = bpftime_is_epoll_handler;
        unsafe { bpftime_fd_hooks(Some(fd::reserve), Some(fd::release), Some(epoll)) };
        true
    })
}
/// # Safety
/// The caller must hold the lifecycle lock for exclusive access to the startup configuration.
pub(super) unsafe fn configure() {
    let layout = unsafe {
        let cfg = bpftime_config();
        apply_config(&mut *cfg);
        AtomicU64::from_ptr(&raw mut (*cfg).task_offsets)
    };
    if layout.load(Acquire) >> 32 == u32::MAX as u64 {
        if let Some(offsets) = btf::task_offsets() {
            layout.store(offsets, Release);
        }
    }
}
// The runtime supplies an initial-exec TLS address. Recursive startup
// operations bypass emulation, while concurrent callers join normal startup.
static STARTER: AtomicPtr<HelperTls> = AtomicPtr::new(null_mut());
fn starting() -> bool {
    let owner = STARTER.load(Acquire);
    !owner.is_null() && owner == unsafe { helper_tls() }
}
pub(super) struct Starting;
impl Starting {
    pub(super) fn enter() -> Self {
        STARTER.store(unsafe { helper_tls() }, Release);
        Self
    }
}
impl Drop for Starting {
    fn drop(&mut self) {
        STARTER.store(null_mut(), Release)
    }
}
fn active() -> bool {
    if starting() || !init() {
        return false;
    }
    let rc = utils::bpftime_start_up();
    if rc < 0 {
        disable()
    }
    rc == 0
}
#[no_mangle]
pub(super) extern "C" fn bpftime_syscall_server_prewarm() -> i32 {
    -i32::from(!active())
}
// Temporary private storage for variable-sized kernel ABI buffers. Never
// re-enter the interposed mmap or munmap through these calls.
struct Buffer(Ptr, usize);
impl Buffer {
    fn new(len: usize) -> Result<Self, i32> {
        if len == 0 {
            return Ok(Self(null_mut(), 0));
        }
        let addr = unsafe { mmap::call(null_mut(), len, 3, 0x22, -1, 0) };
        if addr == MAP_FAILED || addr.is_null() {
            return Err(-ENOMEM);
        }
        Ok(Self(addr, len))
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.1 != 0 {
            unsafe {
                munmap::call(self.0, self.1);
            }
        }
    }
}

#[cfg(all(test, native_tests))]
pub(crate) mod tests;
