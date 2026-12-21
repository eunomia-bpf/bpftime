// SPDX-License-Identifier: MIT
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
use core::{
    mem::{transmute, zeroed},
    ptr::{copy_nonoverlapping, null},
    sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering::*},
};
#[cfg(feature = "verifier")]
type Address = unsafe extern "C" fn();
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
include!(concat!(env!("OUT_DIR"), "/abi.rs"));

mod abi;
use abi::*;
mod analysis;
#[cfg(any(feature = "llvm", feature = "verifier"))]
mod backend;
mod bpf;
mod fd;
mod hooks;
mod perf;

unsafe extern "C" {
    fn dlsym(handle: Ptr, name: Name) -> Ptr;
    fn unsetenv(key: Name) -> i32;
}
const NEXT: Ptr = (-1isize) as Ptr;
const EFAULT: i32 = 14;
const ENOENT: i32 = 2;
const EEXIST: i32 = 17;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const MAP_FAILED: Ptr = (-1isize) as Ptr;
static STATE: AtomicI32 = AtomicI32::new(0);
static KERNEL: AtomicBool = AtomicBool::new(false);
fn kernel() -> bool {
    KERNEL.load(Relaxed)
}

unsafe fn failure() -> i32 {
    -(*__errno_location()).max(1)
}
unsafe fn native(rc: i32) -> i32 {
    if rc == -1 {
        failure()
    } else {
        rc
    }
}
fn edge(rc: i64) -> i64 {
    if (-4095..0).contains(&rc) {
        posix(rc as i32) as i64
    } else {
        rc
    }
}

// Cache only successful resolutions. Calls during initialization or late
// teardown still use the next libc definition, without touching shared state.
macro_rules! originals {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr;)*) => {
        $(mod $name {
            use super::*;
            static ADDRESS: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

            pub(super) unsafe fn resolve() -> Ptr {
                let mut p = ADDRESS.load(Acquire);
                if p.is_null() {
                    let symbol = concat!(stringify!($name), "\0");
                    p = dlsym(NEXT, symbol.as_ptr().cast());
                    if p.is_null() && stringify!($name) == "fopen" {
                        p = dlsym(NEXT, c"fopen64".as_ptr());
                    }
                    ADDRESS.store(p, Release);
                }
                p
            }

            pub(super) unsafe fn call($($arg: $ty),*) -> $ret {
                let p = resolve();
                if p.is_null() {
                    posix(-ENOSYS);
                    return $fail;
                }
                transmute::<Ptr, unsafe extern "C" fn($($ty),*) -> $ret>(p)($($arg),*)
            }
        })*
        unsafe fn resolve_all() -> bool {
            true $(&& !$name::resolve().is_null())*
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
    let rc = syscall::call(n, a, b, c, d, e, f);
    if rc == -1 {
        failure() as i64
    } else {
        rc
    }
}

extern "C" fn disable() {
    STATE.store(-1, Release)
}
unsafe fn init() -> bool {
    init_once(
        &STATE,
        || STARTER.load(Acquire) == bpftime_tls_state(),
        || setup(),
    )
}
unsafe fn setup() -> bool {
    let _guard = Starting::enter();
    if !resolve_all() || atexit(disable) != 0 {
        return false;
    }
    unsetenv(c"LD_PRELOAD".as_ptr());
    KERNEL.store(
        !getenv(c"BPFTIME_RUN_WITH_KERNEL".as_ptr()).is_null(),
        Relaxed,
    );
    let target = getenv(c"BPFTIME_LOG_OUTPUT".as_ptr());
    let target = if target.is_null() || *target == 0 {
        concat!(env!("DEFAULT_LOGGER_OUTPUT_PATH"), "\0")
            .as_ptr()
            .cast()
    } else {
        target
    };
    let levels = env(c"SPDLOG_LEVEL")
        .or_else(|| env(c"BPFTIME_LOG_LEVEL"))
        .unwrap_or_default();
    let level = log_output::level(levels, CStr::from_ptr(target).to_bytes());
    log_output::bpftime_log_setup(target, level, false);
    fd::install();
    true
}
unsafe extern "C" fn configure() {
    let cfg = bpftime_config();
    bpftime_rs_config_from_env(cfg);
    // Startup holds the lifecycle lock. Later servers reuse this layout.
    let layout = AtomicU64::from_ptr(&raw mut (*cfg).task_offsets);
    if layout.load(Acquire) >> 32 == u32::MAX as u64 {
        if let Some(offsets) = btf::task_offsets() {
            layout.store(offsets, Release);
        }
    }
}
#[cfg(feature = "cuda")]
unsafe extern "C" fn cuda(_: Ptr) -> bool {
    unsafe extern "C" {
        fn cuInit(flags: u32) -> i32;
    }
    cuInit(0) == 0
}
// The runtime supplies an initial-exec TLS address. Recursive startup
// operations bypass emulation, while concurrent callers join normal startup.
static STARTER: AtomicPtr<HelperTls> = AtomicPtr::new(null_mut());
pub(super) struct Starting;
impl Starting {
    pub(super) unsafe fn enter() -> Self {
        STARTER.store(bpftime_tls_state(), Release);
        Self
    }
}
impl Drop for Starting {
    fn drop(&mut self) {
        STARTER.store(null_mut(), Release)
    }
}
unsafe fn active() -> bool {
    let owner = STARTER.load(Acquire);
    if (!owner.is_null() && owner == bpftime_tls_state()) || !init() {
        return false;
    }
    #[cfg(feature = "cuda")]
    let gpu = Some(cuda as unsafe extern "C" fn(Ptr) -> bool);
    #[cfg(not(feature = "cuda"))]
    let gpu = None;
    let rc = utils::bpftime_start_up(null_mut(), gpu, configure);
    if rc < 0 {
        disable()
    }
    rc == 0
}
#[no_mangle]
unsafe extern "C" fn bpftime_syscall_server_prewarm() -> i32 {
    if active() {
        0
    } else {
        -1
    }
}
#[cfg(not(feature = "preload"))]
#[no_mangle]
unsafe extern "C" fn bpftime_context_hooks(enable: bool) {
    if enable {
        if init() {
            fd::install()
        }
    } else {
        bpftime_fd_hooks(None, None, bpftime_is_epoll_handler)
    }
}

// Temporary private storage for variable-sized kernel ABI buffers. Never
// re-enter the interposed mmap or munmap through these calls.
struct Buffer(Ptr, usize);
impl Buffer {
    unsafe fn new(len: usize) -> Result<Self, i32> {
        if len == 0 {
            return Ok(Self(null_mut(), 0));
        }
        let addr = mmap::call(null_mut(), len, 3, 0x22, -1, 0);
        if addr == MAP_FAILED || addr.is_null() {
            Err(-ENOMEM)
        } else {
            Ok(Self(addr, len))
        }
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
