// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_runtime::*;
use core::ffi::{c_char, c_void, CStr};
use core::fmt::NumBuffer;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

use bpftime_attach_base::{suppress_callbacks, tls};
#[cfg(target_os = "linux")]
mod dlopen;
mod loader;
use loader::*;
#[cfg(target_os = "linux")]
mod ipc;
#[cfg(target_os = "linux")]
use {bpftime_attach_base::linux, bpftime_syscall_trace::*, dlopen::*, ipc::*};
mod session;

use session::*;
type Args = *const c_char;
type Ptr = *mut c_void;
static PRELOAD_CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static ACTIVE: AtomicBool = AtomicBool::new(false);
#[no_mangle]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

unsafe extern "C" {
    safe fn getpid() -> i32;
    safe fn pthread_self() -> usize;
    #[cfg(target_os = "linux")]
    fn pthread_setcancelstate(state: i32, old: *mut i32) -> i32;
    #[cfg(not(test))]
    fn sched_yield() -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Ptr) -> i32;
}

#[cfg(not(target_os = "linux"))]
fn start_agent_ipc() {}
#[cfg(not(target_os = "linux"))]
fn forward_refresh(_: Args) -> bool {
    false
}

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
static FINI: extern "C" fn() = fini;

#[cfg(not(test))]
extern "C" fn fini() {
    unsafe {
        #[cfg(target_os = "linux")]
        stop_agent_ipc();
        if state() == IDLE || child(getpid()) {
            return;
        }
        // Block new callbacks before exit waits for the updater. In-flight
        // callbacks can finish, and suppression stays set even on timeout.
        bpftime_attach_base::process_attach_callbacks_suppressed.store(true, Release);
        let clock = || clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        if exit(pthread_self(), || {
            if start == 0 || clock().wrapping_sub(start) >= 1_000_000_000 {
                return false;
            }
            sched_yield();
            true
        }) {
            #[cfg(target_os = "linux")]
            bpftime_trace_end();
            if !PRELOAD_CTX.load(Acquire).is_null() && bpftime_global_shm_is_initialized() {
                leave_shm(getpid(), false);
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
    ACTIVE.store(false, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

unsafe fn attach(data: Args) -> i32 {
    let ctx = PRELOAD_CTX.load(Acquire);
    if ctx.is_null() {
        if let Err(rc) = open_shm() {
            return rc;
        }
    }
    options(bytes(data), true, set_override);
    if !ctx.is_null() {
        return match detach(ctx) {
            0 => arm(ctx),
            rc => rc,
        };
    }
    let ctx = bpftime_attach_ctx_create();
    if !ctx.is_null() {
        PRELOAD_CTX.store(ctx, Release);
        if initialize(ctx).is_some() {
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
            return 0;
        }
        PRELOAD_CTX.store(null_mut(), Release);
        bpftime_ctx_destroy(ctx);
    }
    bpftime_destroy_global_shm();
    INVALID
}

#[cfg(feature = "cuda")]
mod fatbin;
#[cfg(feature = "rocm")]
mod profiler;
unsafe fn initialize(ctx: Ptr) -> Option<()> {
    #[cfg(feature = "bpftime_frida")]
    (bpftime_frida::register(ctx) >= 0).then_some(())?;
    #[cfg(feature = "bpftime_inline_hook")]
    (bpftime_inline_hook::register(ctx) >= 0).then_some(())?;
    #[cfg(feature = "bpftime_trap")]
    (bpftime_trap::register(ctx) >= 0).then_some(())?;
    #[cfg(feature = "cuda")]
    core::ptr::NonNull::new(bpftime_nv_attach_impl::bpftime_cuda_factory(ctx))?;
    #[cfg(feature = "rocm")]
    (bpftime_rocm_register(ctx) >= 0).then_some(())?;
    #[cfg(target_os = "linux")]
    (bpftime_trace_register(ctx) >= 0).then_some(())?;
    (arm(ctx) == 0).then_some(())?;
    #[cfg(target_os = "linux")]
    bpftime_trace_start();
    Some(())
}

#[forbid(unsafe_code)]
fn message<'a>(buf: &'a mut [u8], parts: [&str; 3]) -> &'a [u8] {
    let len = parts.map(str::len).iter().sum();
    let out = buf.get_mut(..len).unwrap_or_default();
    for (dst, byte) in out.iter_mut().zip(parts.into_iter().flat_map(str::bytes)) {
        *dst = byte;
    }
    out
}

unsafe fn arm(ctx: Ptr) -> i32 {
    let old = suppress_callbacks(true);
    let mut failed = 0;
    let rc = bpftime_attach_ctx_init_from_handlers(ctx, &mut failed);
    suppress_callbacks(old);
    let pid = getpid();
    if rc < 0 || !bpftime_agent_pid(pid, true) {
        bpftime_attach_ctx_destroy_all(ctx);
        return if rc < 0 { rc } else { -11 };
    }
    ACTIVE.store(true, Release);
    if failed == 0 {
        log_emit(2, b"Attach successfully");
    } else {
        let mut digits = NumBuffer::new();
        let n = failed.format_into(&mut digits);
        let parts = ["Attach finished with ", n, " handler(s) not instantiated"];
        log_emit(3, message(&mut [0; 80], parts));
    }
    0
}

// The runtime unmaps the segment at fork. Only a single-threaded fork
// can reuse the private backend without inheriting locks from lost threads.
#[cfg(target_os = "linux")]
unsafe fn reopen_child(ctx: Ptr, pid: i32) -> i32 {
    // Resolve optionally to retain the older glibc baseline.
    let single = dlsym(null_mut(), c"__libc_single_threaded".as_ptr()).cast::<u8>();
    if single.as_ref() != Some(&1) {
        return INVALID;
    }
    with_shm_lock(|| {
        // Rebuild programs before running callbacks against a new mapping.
        if detach(ctx) != 0 || open_shm().is_err() {
            return INVALID;
        }
        let rc = arm(ctx);
        if rc == 0 {
            OWNER.store(pid, SeqCst);
        } else {
            bpftime_destroy_global_shm();
        }
        rc
    })
}

unsafe fn update_session(op: i32, data: Args) -> i32 {
    let pid = getpid();
    let inherited = child(pid);
    if inherited && (op != LATE || bpftime_global_shm_is_initialized()) {
        return INVALID;
    }
    // A cancelled updater would leave the session permanently busy.
    #[cfg(target_os = "linux")]
    let previous = {
        const PTHREAD_CANCEL_DISABLE: i32 = 1;
        let mut old = 0;
        if pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &mut old) != 0 {
            return INVALID;
        }
        old
    };
    let result = update(pthread_self(), || {
        loader_depth(1);
        let ctx = PRELOAD_CTX.load(Acquire);
        let rc = match op {
            REFRESH => with_shm_lock(|| attach(data)),
            DETACH => detach(ctx),
            LATE if !ACTIVE.load(Acquire) => 0,
            #[cfg(target_os = "linux")]
            LATE if inherited => reopen_child(ctx, pid),
            LATE if !inherited => bpftime_attach_ctx_attach_uninstantiated(ctx),
            _ => INVALID,
        };
        if op == REFRESH && rc == 0 {
            start_agent_ipc();
        }
        loader_depth(-1);
        rc
    });
    #[cfg(target_os = "linux")]
    pthread_setcancelstate(previous, null_mut());
    result
}

#[inline(never)]
fn set_override(name: &CStr, value: &[u8]) {
    let mut buf = [0u8; 4096];
    if let Some(dst) = buf[..4095].get_mut(..value.len()) {
        dst.copy_from_slice(value);
        unsafe { setenv(name.as_ptr(), buf.as_ptr().cast(), 1) };
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_control(data: Args) {
    bpftime_agent_injected.store(true, Release);
    if update_session(REFRESH, data) == BUSY {
        start_agent_ipc();
        #[cfg(target_os = "linux")]
        forward_refresh(data);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    bpftime_agent_injected.store(true, Release);
    *resident = 0;
    *resident = start_agent(data).into();
}

// The loader supplies a nullable, NUL-terminated argument and a writable
// residency flag. Only the winning initializer may publish a context.
unsafe fn start_agent(data: Args) -> bool {
    let pid = getpid();
    if child(pid) || skip_agent(None) {
        return false;
    }
    loader_depth(1);
    let init = || match with_shm_lock(|| attach(data)) {
        0 => {
            start_agent_ipc();
            true
        }
        // A co-preloaded server may create the segment on its first BPF call.
        #[cfg(target_os = "linux")]
        rc if rc == -ENOENT && !bpftime_agent_injected.load(Acquire) => start_agent_ipc(),
        _ => false,
    };
    let ready = if forward_refresh(data) {
        false
    } else if let Some(control) = resident_control() {
        control(data);
        false
    } else {
        match start(pid, init) {
            Ok(ready) => ready,
            Err(READY | UPDATING) => {
                if options(bytes(data), false, set_override) {
                    bpftime_agent_control(data);
                } else {
                    start_agent_ipc();
                }
                true
            }
            _ => false,
        }
    };
    loader_depth(-1);
    ready
}

// Linux waits for the hooked main, after the VM factories have registered.
#[cfg(all(target_os = "macos", not(test)))]
#[used]
#[link_section = "__DATA,__mod_init_func"]
static INIT: extern "C" fn() = start_preload;

#[cfg(not(test))]
extern "C" fn start_preload() {
    #[cfg(target_os = "macos")]
    if !preload_ready() {
        return;
    }
    bpftime_agent_injected.store(false, Release);
    unsafe { start_agent(c"".as_ptr()) };
}

#[cfg(target_os = "linux")]
#[no_mangle]
unsafe extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        start_agent(c"".as_ptr());
    }
}
