// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
use core::ffi::{c_char, c_void, CStr};
use core::fmt::NumBuffer;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::*};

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
static PUBLISHED: AtomicBool = AtomicBool::new(false);
static SYNC_REQ: AtomicU64 = AtomicU64::new(0);
static SYNC_DONE: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
#[allow(unsafe_code)]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

#[allow(unsafe_code)]
unsafe extern "C" {
    safe fn getpid() -> i32;
    safe fn pthread_self() -> usize;
    #[cfg(not(test))]
    safe fn sched_yield() -> i32;
    #[cfg(not(test))]
    safe fn usleep(usec: u32) -> i32;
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
    #[cfg(target_os = "linux")]
    stop_agent_ipc();
    let pid = getpid();
    return_if!(state() == IDLE);
    if child(pid) {
        // Never wait on an inherited updater or tear down parent backends.
        return_if!(ACTIVE.swap(0, AcqRel) != pid);
    } else {
        let clock = || clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        let wait = || {
            if start == 0 || clock().wrapping_sub(start) >= 1_000_000_000 {
                return false;
            }
            sched_yield();
            true
        };
        return_if!(!exit(pthread_self(), wait));
        ACTIVE.store(0, Release);
        unsafe { bpftime_attach_base::process_attach_callbacks_suppressed.store(true, Release) };
        #[cfg(target_os = "linux")]
        bpftime_trace_end();
        return_if!(PRELOAD_CTX.load(Acquire).is_null());
    }
    if bpftime_global_shm_is_initialized() {
        leave_shm(pid, false);
    }
}

const REFRESH: i32 = 0;
const DETACH: i32 = 1;
const LATE: i32 = 2;
const SYNC_REFRESH: i32 = 3;

#[allow(unsafe_code)]
unsafe fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| unsafe { bpftime_attach_ctx_destroy_all(ctx) })
}

#[allow(unsafe_code)]
fn refresh(data: &[u8], ipc: bool) -> i32 {
    let rc = with_shm_lock(|| {
        let ctx = PRELOAD_CTX.load(Acquire);
        if ctx.is_null() {
            let opened = unsafe { open_shm() };
            // open_shm() serializes bootstrap() inside with_shm_lock before returning.
            if skip_agent(None) {
                if opened.is_ok() {
                    unsafe { bpftime_destroy_global_shm() };
                }
                return INVALID;
            }
            if let Err(rc) = opened {
                return rc;
            }
        }
        options(data, true, set_override);
        if !ctx.is_null() {
            // Trace registration is last. Retire a partially registered
            // context instead of starting an uninitialized trace.
            if !cfg!(target_os = "linux") || !unsafe { bpftime_backend(ctx, 2) }.is_null() {
                let rc = unsafe { detach(ctx) };
                return_if!(rc != 0, rc);
                return unsafe { arm(ctx) };
            }
            let rc = unsafe { bpftime_attach_ctx_destroy(ctx) };
            return_if!(rc < 0, rc);
            PRELOAD_CTX.store(null_mut(), Release);
        }
        let ctx = bpftime_attach_ctx_create();
        if !ctx.is_null() {
            PRELOAD_CTX.store(ctx, Release);
            if unsafe { initialize(ctx) }.is_some() {
                return 0;
            }
            // A busy callback still pins the mapping. Keep the context so a
            // retry must detach it before reusing the mapping.
            let rc = unsafe { bpftime_attach_ctx_destroy(ctx) };
            return_if!(rc < 0, rc);
            PRELOAD_CTX.store(null_mut(), Release);
        }
        unsafe { bpftime_destroy_global_shm() };
        INVALID
    });
    #[cfg(target_os = "linux")]
    if rc == 0 && ipc {
        start_agent_ipc();
    }
    rc
}

#[cfg(feature = "cuda")]
mod fatbin;
#[cfg(all(feature = "rocm", not(test)))]
mod profiler;
#[allow(unsafe_code)]
unsafe fn initialize(ctx: Ptr) -> Option<()> {
    // Registration and initial arming share exclusive access to the new context.
    unsafe {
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
        (arm(ctx) == 0).then_some(())
    }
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
    // A shared PID slot can survive execve or PID reuse.
    if !PUBLISHED.swap(true, AcqRel) {
        unsafe {
            #[cfg(target_os = "linux")]
            bpftime_trace_start();
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
        }
    }
    0
}

#[allow(unsafe_code)]
fn update_session_once(op: i32, data: &[u8]) -> i32 {
    return_if!(op != LATE && child(getpid()), INVALID);
    update(pthread_self(), || {
        #[cfg(target_os = "linux")]
        let _scope = enter_loader();
        let ctx = PRELOAD_CTX.load(Acquire);
        match op {
            REFRESH => refresh(data, true),
            SYNC_REFRESH => refresh(data, false),
            DETACH => unsafe { detach(ctx) },
            LATE if active_here() => unsafe { bpftime_attach_ctx_attach_uninstantiated(ctx) },
            LATE => 0,
            _ => INVALID,
        }
    })
}

fn update_session(op: i32, data: &[u8]) -> i32 {
    let before = SYNC_REQ.load(SeqCst);
    let rc = update_session_once(op, data);
    if op == DETACH {
        if rc == 0 {
            // Cancel stale pre-detach sync requests so they cannot re-arm probes.
            SYNC_DONE.fetch_max(before, SeqCst);
        }
        return rc;
    }
    let req = SYNC_REQ.load(SeqCst);
    if SYNC_DONE.load(SeqCst) < req {
        sync_local_agent(req, false);
    }
    rc
}

// Wait is strictly bounded (no unbounded waits per project policy); any remaining
// SYNC_REQ > SYNC_DONE is still drained by the active updater on completion.
#[allow(unsafe_code)]
fn sync_local_agent(target: u64, wait: bool) {
    let pid = getpid();
    return_if!(child(pid));
    #[cfg(target_os = "linux")]
    let _scope = enter_loader();
    let busy_state = || matches!(state(), STARTING | UPDATING);
    let wait_state = || {
        #[cfg(not(test))]
        for i in 0..216 {
            if SYNC_DONE.load(SeqCst) >= target || !busy_state() {
                break;
            }
            if i < 16 {
                sched_yield();
            } else {
                // Give a concurrent Frida patch ~1 ms per step, <= 200 ms total.
                usleep(1000);
            }
        }
    };
    for _ in 0..64 {
        return_if!(SYNC_DONE.load(SeqCst) >= target);
        let goal = SYNC_REQ.load(SeqCst);
        let mut init_rc = 0;
        let init = || {
            init_rc = refresh(&[], false);
            init_rc == 0 || (init_rc < 0 && !PRELOAD_CTX.load(Acquire).is_null())
        };
        match start(pid, init) {
            Ok(_) => {
                if init_rc == 0 {
                    SYNC_DONE.fetch_max(goal, SeqCst);
                } else if init_rc == -11 {
                    if !wait || is_updater(pthread_self()) {
                        return_if!(busy_state());
                    }
                    wait_state();
                } else {
                    // Fatal refresh error (e.g. filtered out): do not strand
                    // this goal for later retries.
                    SYNC_DONE.fetch_max(goal, SeqCst);
                    return;
                }
            }
            Err(READY) => {
                let op = if active_here() { LATE } else { SYNC_REFRESH };
                let rc = update_session_once(op, &[]);
                if rc == 0 {
                    SYNC_DONE.fetch_max(goal, SeqCst);
                } else if rc == BUSY || rc == -11 {
                    if !wait || is_updater(pthread_self()) {
                        return_if!(busy_state());
                    }
                    wait_state();
                } else {
                    SYNC_DONE.fetch_max(goal, SeqCst);
                    return;
                }
            }
            Err(STARTING | UPDATING) => {
                if !wait || is_updater(pthread_self()) {
                    return_if!(busy_state());
                }
                wait_state();
            }
            Err(_) => return,
        }
    }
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
    if data.is_null() {
        let target = SYNC_REQ.fetch_add(1, SeqCst) + 1;
        sync_local_agent(target, true);
        return;
    }
    bpftime_agent_injected.store(true, Release);
    return_if!(update_session(REFRESH, unsafe { bytes(data) }) != BUSY);
    #[cfg(target_os = "linux")]
    {
        start_agent_ipc();
        unsafe { forward_refresh(data) };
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
    let data = if data.is_null() { c"".as_ptr() } else { data };
    let pid = getpid();
    return_if!(child(pid), false);
    #[cfg(target_os = "linux")]
    let _scope = enter_loader();
    let init = || match refresh(unsafe { bytes(data) }, true) {
        0 => true,
        // Failed teardown pins both the mapping and the injected library. Keep
        // the session available for refresh, detach and exit even if IPC fails.
        rc if rc < 0 && !PRELOAD_CTX.load(Acquire).is_null() => {
            #[cfg(target_os = "linux")]
            start_agent_ipc();
            true
        }
        // A co-preloaded server may create the segment on its first BPF call.
        #[cfg(target_os = "linux")]
        rc if rc == -linux::ENOENT && !bpftime_agent_injected.load(Acquire) => start_agent_ipc(),
        _ => false,
    };
    #[cfg(target_os = "linux")]
    return_if!(unsafe { forward_refresh(data) }, false);
    if let Some(control) = resident_control() {
        unsafe { control(data) };
        return false;
    }
    let ready = match start(pid, init) {
        Ok(ready) => ready,
        Err(READY | UPDATING) => {
            if options(unsafe { bytes(data) }, false, set_override) {
                unsafe { bpftime_agent_control(data) };
            } else {
                #[cfg(target_os = "linux")]
                start_agent_ipc();
            }
            true
        }
        _ => false,
    };
    if matches!(state(), READY | IDLE) {
        let req = SYNC_REQ.load(SeqCst);
        if SYNC_DONE.load(SeqCst) < req {
            sync_local_agent(req, false);
        }
    }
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
extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        unsafe { start_agent(c"".as_ptr()) };
    }
}
