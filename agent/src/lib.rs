// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
use core::ffi::{c_char, c_void, CStr};
use core::fmt::NumBuffer;
#[cfg(any(target_os = "linux", all(feature = "rocm", not(test))))]
use core::ptr::null;
use core::ptr::null_mut;
#[cfg(target_os = "linux")]
use core::sync::atomic::AtomicI32;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

use bpftime_attach_base::suppress_callbacks;
#[cfg(target_os = "linux")]
mod dlopen;
mod loader;
use loader::*;
#[cfg(target_os = "linux")]
mod ipc;
#[cfg(target_os = "linux")]
use {
    bpftime_attach_base::{linux, tls},
    bpftime_syscall_trace::*,
    dlopen::*,
    ipc::*,
};
mod session;

use session::*;
type Args = *const c_char;
type Ptr = *mut c_void;
static PRELOAD_CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[no_mangle]
#[allow(unsafe_code)]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

#[allow(unsafe_code)]
unsafe extern "C" {
    safe fn getpid() -> i32;
    safe fn pthread_self() -> usize;
    #[cfg(not(test))]
    fn sched_yield() -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Ptr) -> i32;
}

fn active_here() -> bool {
    let pid = ACTIVE.load(Acquire);
    pid != 0 && pid == getpid()
}

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
#[allow(unsafe_code)]
static FINI: extern "C" fn() = fini;

#[cfg(not(test))]
#[allow(unsafe_code)]
extern "C" fn fini() {
    unsafe {
        #[cfg(target_os = "linux")]
        stop_agent_ipc();
        let pid = getpid();
        return_if!(state() == IDLE);
        if child(pid) {
            // Never wait on an inherited updater or tear down parent backends.
            if ACTIVE.swap(0, AcqRel) == pid && bpftime_global_shm_is_initialized() {
                leave_shm(pid, false);
            }
            return;
        }
        let clock = || clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        if exit(pthread_self(), || {
            return_if!(
                start == 0 || clock().wrapping_sub(start) >= 1_000_000_000,
                false
            );
            sched_yield();
            true
        }) {
            ACTIVE.store(0, Release);
            bpftime_attach_base::process_attach_callbacks_suppressed.store(true, Release);
            #[cfg(target_os = "linux")]
            bpftime_trace_end();
            if !PRELOAD_CTX.load(Acquire).is_null() && bpftime_global_shm_is_initialized() {
                leave_shm(pid, false);
            }
        }
    }
}

#[cfg(target_os = "linux")]
const ENOENT: i32 = 2;
const REFRESH: i32 = 0;
const DETACH: i32 = 1;
const LATE: i32 = 2;

#[allow(unsafe_code)]
unsafe fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| unsafe { bpftime_attach_ctx_destroy_all(ctx) })
}

#[allow(unsafe_code)]
unsafe fn attach(data: Args) -> i32 {
    let ctx = PRELOAD_CTX.load(Acquire);
    if ctx.is_null() {
        if let Err(rc) = unsafe { open_shm() } {
            return rc;
        }
    }
    options(unsafe { bytes(data) }, true, set_override);
    if !ctx.is_null() {
        return match unsafe { detach(ctx) } {
            0 => unsafe { arm(ctx) },
            rc => rc,
        };
    }
    let ctx = bpftime_attach_ctx_create();
    if !ctx.is_null() {
        PRELOAD_CTX.store(ctx, Release);
        if unsafe { initialize(ctx) }.is_some() {
            unsafe { setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0) };
            return 0;
        }
        PRELOAD_CTX.store(null_mut(), Release);
        unsafe { bpftime_ctx_destroy(ctx) };
    }
    unsafe { bpftime_destroy_global_shm() };
    INVALID
}

#[cfg(feature = "cuda")]
mod fatbin;
#[cfg(all(feature = "rocm", not(test)))]
mod profiler;
#[allow(unsafe_code)]
unsafe fn initialize(ctx: Ptr) -> Option<()> {
    #[cfg(feature = "bpftime_frida")]
    (unsafe { bpftime_frida::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "bpftime_inline_hook")]
    (unsafe { bpftime_inline_hook::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "bpftime_trap")]
    (unsafe { bpftime_trap::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "cuda")]
    core::ptr::NonNull::new(unsafe { bpftime_nv_attach_impl::bpftime_cuda_factory(ctx) })?;
    #[cfg(feature = "rocm")]
    (unsafe { bpftime_rocm_register(ctx) } >= 0).then_some(())?;
    #[cfg(target_os = "linux")]
    (unsafe { bpftime_trace_register(ctx) } >= 0).then_some(())?;
    (unsafe { arm(ctx) } == 0).then_some(())?;
    #[cfg(target_os = "linux")]
    unsafe {
        bpftime_trace_start()
    };
    Some(())
}

fn message<'a>(buf: &'a mut [u8], parts: [&str; 3]) -> &'a [u8] {
    let len = parts.map(str::len).iter().sum();
    let out = buf.get_mut(..len).unwrap_or_default();
    for (dst, byte) in out.iter_mut().zip(parts.into_iter().flat_map(str::bytes)) {
        *dst = byte;
    }
    out
}

#[allow(unsafe_code)]
unsafe fn arm(ctx: Ptr) -> i32 {
    let old = unsafe { suppress_callbacks(true) };
    let mut failed = 0;
    let rc = unsafe { bpftime_attach_ctx_init_from_handlers(ctx, &mut failed) };
    unsafe { suppress_callbacks(old) };
    let pid = getpid();
    if rc < 0 || !bpftime_agent_pid(pid, true) {
        unsafe { bpftime_attach_ctx_destroy_all(ctx) };
        return if rc < 0 { rc } else { -11 };
    }
    ACTIVE.store(pid, Release);
    if failed == 0 {
        unsafe { log_emit(2, b"Attach successfully") };
    } else {
        let mut digits = NumBuffer::new();
        let n = failed.format_into(&mut digits);
        let parts = ["Attach finished with ", n, " handler(s) not instantiated"];
        unsafe { log_emit(3, message(&mut [0; 80], parts)) };
    }
    0
}

#[allow(unsafe_code)]
unsafe fn update_session(op: i32, data: Args) -> i32 {
    if op != LATE && child(getpid()) {
        return INVALID;
    }
    update(pthread_self(), || {
        loader_depth(1);
        let ctx = PRELOAD_CTX.load(Acquire);
        let rc = match op {
            REFRESH => with_shm_lock(|| unsafe { attach(data) }),
            DETACH => unsafe { detach(ctx) },
            LATE if active_here() => unsafe { bpftime_attach_ctx_attach_uninstantiated(ctx) },
            LATE => 0,
            _ => INVALID,
        };
        #[cfg(target_os = "linux")]
        if op == REFRESH && rc == 0 {
            unsafe { start_agent_ipc() };
        }
        loader_depth(-1);
        rc
    })
}

#[inline(never)]
#[allow(unsafe_code)]
fn set_override(name: &CStr, value: &[u8]) {
    let mut buf = [0u8; 4096];
    if let Some(dst) = buf[..4095].get_mut(..value.len()) {
        dst.copy_from_slice(value);
        unsafe { setenv(name.as_ptr(), buf.as_ptr().cast(), 1) };
    }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_agent_control(data: Args) {
    bpftime_agent_injected.store(true, Release);
    if unsafe { update_session(REFRESH, data) } == BUSY {
        #[cfg(target_os = "linux")]
        unsafe {
            start_agent_ipc();
            forward_refresh(data)
        };
    }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    bpftime_agent_injected.store(true, Release);
    *resident = 0;
    *resident = unsafe { start_agent(data) }.into();
}

// The loader supplies a nullable, NUL-terminated argument and a writable
// residency flag. Only the winning initializer may publish a context.
#[allow(unsafe_code)]
unsafe fn start_agent(data: Args) -> bool {
    let pid = getpid();
    return_if!(child(pid) || skip_agent(None), false);
    loader_depth(1);
    let init = || match with_shm_lock(|| unsafe { attach(data) }) {
        0 => {
            #[cfg(target_os = "linux")]
            unsafe {
                start_agent_ipc()
            };
            true
        }
        // A co-preloaded server may create the segment on its first BPF call.
        #[cfg(target_os = "linux")]
        rc if rc == -ENOENT && !bpftime_agent_injected.load(Acquire) => unsafe {
            start_agent_ipc()
        },
        _ => false,
    };
    #[cfg(target_os = "linux")]
    let forwarded = unsafe { forward_refresh(data) };
    #[cfg(not(target_os = "linux"))]
    let forwarded = false;
    let ready = if forwarded {
        false
    } else if let Some(control) = resident_control() {
        unsafe { control(data) };
        false
    } else {
        match start(pid, init) {
            Ok(ready) => ready,
            Err(READY | UPDATING) => {
                if options(unsafe { bytes(data) }, false, set_override) {
                    unsafe { bpftime_agent_control(data) };
                } else {
                    #[cfg(target_os = "linux")]
                    unsafe {
                        start_agent_ipc()
                    };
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
#[allow(unsafe_code)]
static INIT: extern "C" fn() = start_preload;

#[cfg(not(test))]
#[allow(unsafe_code)]
extern "C" fn start_preload() {
    #[cfg(target_os = "macos")]
    return_if!(!preload_ready());
    bpftime_agent_injected.store(false, Release);
    unsafe { start_agent(c"".as_ptr()) };
}

#[cfg(target_os = "linux")]
#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        unsafe { start_agent(c"".as_ptr()) };
    }
}
