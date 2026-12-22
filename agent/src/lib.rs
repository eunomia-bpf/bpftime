// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;
use bpftime_runtime_rs::{attach, prog, shm};

use bpftime_runtime_rs::{
    logger::log_emit,
    shm::{agent_config, open_shm, read_agent_epoch, with_shm_lock},
};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering::*};

#[cfg(target_os = "linux")]
use bpftime_attach_base::linux;
use bpftime_attach_base::{process_attach_callbacks_suppressed, suppress_callbacks, tls};
#[cfg(target_os = "linux")]
mod dlopen;
mod loader;
use loader::*;
#[cfg(target_os = "linux")]
mod ipc;
#[cfg(target_os = "linux")]
use {dlopen::*, ipc::*};
mod session;

use session::*;
type Args = *const c_char;
type Ptr = *mut c_void;
static PRELOAD_CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static ACTIVE: AtomicI32 = AtomicI32::new(0);
#[no_mangle]
static injected_with_frida: AtomicBool = AtomicBool::new(true);

extern "C" {
    fn snprintf(buf: *mut u8, size: usize, fmt: Args, ...) -> i32;
    fn getpid() -> i32;
    fn pthread_self() -> usize;
    fn sched_yield() -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;

}

#[cfg(target_os = "linux")]
use bpftime_syscall_trace::*;

#[cfg(not(target_os = "linux"))]
fn start_agent_ipc() {}

fn active_here() -> bool {
    let pid = ACTIVE.load(Acquire);
    pid != 0 && pid == unsafe { getpid() }
}

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
static FINI: extern "C" fn() = bpftime_agent_exit;

#[no_mangle]
extern "C" fn bpftime_agent_exit() {
    unsafe {
        #[cfg(target_os = "linux")]
        stop_agent_ipc();
        if state() == IDLE || child(getpid()) {
            return;
        }
        let clock = || prog::clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        if exit(pthread_self(), || {
            if start == 0 || clock().wrapping_sub(start) >= 1_000_000_000 {
                return false;
            }
            sched_yield();
            true
        }) {
            process_attach_callbacks_suppressed.store(true, Release);
            #[cfg(target_os = "linux")]
            bpftime_trace_end();
            if !PRELOAD_CTX.load(Acquire).is_null() && shm::initialized() {
                shm::agent_pid(getpid(), false);
            }
        }
    }
}

#[cfg(target_os = "linux")]
const ENOENT: i32 = 2;
const REFRESH: i32 = 0;
const DETACH: i32 = 1;
const LATE: i32 = 2;

unsafe fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    if ctx.is_null() {
        return 0;
    }
    let rc = attach::run(ctx, 5, -1);
    if rc == 0 {
        shm::agent_pid(getpid(), false);
    }
    rc
}

unsafe fn attach(data: Args) -> i32 {
    let ctx = PRELOAD_CTX.load(Acquire);
    if !ctx.is_null() {
        parse_injected_args(data, true);
        return match detach(ctx) {
            0 => arm(ctx),
            rc => rc,
        };
    }
    if let Err(rc) = open_shm() {
        return rc;
    }
    parse_injected_args(data, true);
    let ctx = attach::create();
    if !ctx.is_null() {
        PRELOAD_CTX.store(ctx, Release);
        if initialize(ctx) {
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
            return 0;
        }
        PRELOAD_CTX.store(null_mut(), Release);
        attach::destroy(ctx);
    }
    shm::detach();
    INVALID
}

#[cfg(feature = "cuda")]
mod fatbin;
#[cfg(feature = "rocm")]
mod profiler;
unsafe fn initialize(ctx: Ptr) -> bool {
    #[cfg(feature = "bpftime_frida")]
    if bpftime_frida::register(ctx) < 0 {
        return false;
    }
    #[cfg(feature = "bpftime_inline_hook")]
    if bpftime_inline_hook::register(ctx) < 0 {
        return false;
    }
    #[cfg(feature = "bpftime_trap")]
    if bpftime_trap::register(ctx) < 0 {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        extern "C" {
            static bpftime_cuda_factory: unsafe extern "C" fn(Ptr) -> Ptr;
        }
        if bpftime_cuda_factory(ctx).is_null() {
            return false;
        }
    }
    #[cfg(feature = "rocm")]
    {
        extern "C" {
            fn bpftime_rocm_register(ctx: Ptr) -> i32;
        }
        if bpftime_rocm_register(ctx) < 0 {
            return false;
        }
    }
    #[cfg(target_os = "linux")]
    if bpftime_trace_register(ctx) < 0 {
        return false;
    }
    if arm(ctx) != 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    bpftime_trace_start();
    true
}

unsafe fn report_attach(failed: i32) {
    let mut buf = [0u8; 80];
    let (level, line): (_, &[u8]) = if failed == 0 {
        (2, b"Attach successfully")
    } else {
        let fmt = c"Attach finished with %d handler(s) not instantiated";
        let n = snprintf(buf.as_mut_ptr(), buf.len(), fmt.as_ptr(), failed);
        (3, buf.get(..n as usize).unwrap_or_default())
    };
    log_emit(level, line);
}

unsafe fn arm(ctx: Ptr) -> i32 {
    let rc = attach_handlers(ctx);
    let pid = getpid();
    if rc < 0 || !shm::agent_pid(pid, true) {
        attach::run(ctx, 5, -1);
        return if rc < 0 { rc } else { -11 };
    }
    ACTIVE.store(pid, Release);
    report_attach(rc);
    0
}

unsafe fn update_session(op: i32, data: Args) -> i32 {
    if child(getpid()) {
        return INVALID;
    }
    update(pthread_self(), || {
        loader_depth(1);
        let ctx = PRELOAD_CTX.load(Acquire);
        let rc = match op {
            REFRESH => with_shm_lock(|| attach(data)),
            DETACH => detach(ctx),
            LATE if active_here() => attach::run(ctx, 1, -1),
            LATE => 0,
            _ => INVALID,
        };
        if op == REFRESH && rc == 0 {
            start_agent_ipc();
        }
        loader_depth(-1);
        rc
    })
}

#[inline(never)]
unsafe fn set_override(name: &CStr, value: &[u8]) {
    let mut buf = [0u8; 4096];
    if let Some(dst) = buf[..4095].get_mut(..value.len()) {
        dst.copy_from_slice(value);
        setenv(name.as_ptr(), buf.as_ptr().cast(), 1);
    }
}

unsafe fn parse_injected_args(data: Args, apply: bool) -> bool {
    !data.is_null()
        && options(CStr::from_ptr(data).to_bytes(), apply, |name, value| {
            set_override(name, value)
        })
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_control(data: Args) {
    injected_with_frida.store(true, Release);
    if update_session(REFRESH, data) == BUSY {
        start_agent_ipc();
        #[cfg(target_os = "linux")]
        forward_refresh(data);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: *mut i32) {
    injected_with_frida.store(true, Release);
    start_agent(data, resident);
}

// The loader supplies a nullable, NUL-terminated argument and a writable
// residency flag. Only the winning initializer may publish a context.
unsafe fn start_agent(data: Args, resident: *mut i32) {
    let pid = getpid();
    *resident = 0;
    if child(pid) || skip_agent(null()) {
        return;
    }
    loader_depth(1);
    if !delegate_to_resident(data) {
        match start(pid, || {
            let rc = with_shm_lock(|| attach(data));
            if rc != 0 {
                // A co-preloaded server can create the segment on its first BPF call.
                // Only an explicitly requested listener can defer attachment to refresh.
                #[cfg(target_os = "linux")]
                if rc == -ENOENT && !injected_with_frida.load(Acquire) {
                    return start_agent_ipc();
                }
                return false;
            }
            start_agent_ipc();
            true
        }) {
            Ok(ready) => *resident = ready.into(),
            Err(READY | UPDATING) if parse_injected_args(data, false) => {
                bpftime_agent_control(data);
                *resident = 1;
            }
            Err(READY | UPDATING) => {
                start_agent_ipc();
                *resident = 1;
            }
            _ => (),
        }
    }
    loader_depth(-1);
}

// Linux waits for the hooked main, after the VM factories have registered.
#[cfg(all(target_os = "macos", not(test)))]
#[used]
#[link_section = "__DATA,__mod_init_func"]
static INIT: unsafe extern "C" fn() = start_preload;

#[cfg(not(test))]
unsafe extern "C" fn start_preload() {
    #[cfg(target_os = "macos")]
    if !preload_ready() {
        return;
    }
    injected_with_frida.store(false, Release);
    start_agent(c"".as_ptr(), &mut 0);
}

#[cfg(target_os = "linux")]
#[no_mangle]
unsafe extern "C" fn _bpftime__setup_syscall_trace_callback(hook: *mut c_void) {
    if !hook.is_null() && !skip_agent(null()) {
        install_syscall_hook(&mut *hook.cast());
        start_agent(c"".as_ptr(), &mut 0);
    }
}
