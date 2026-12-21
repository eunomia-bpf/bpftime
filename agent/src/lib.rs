// SPDX-License-Identifier: MIT
#![no_std]

use core::ffi::{c_char, c_void, CStr};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering::*};

#[cfg(target_os = "linux")]
#[macro_use]
mod linux;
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
    fn __bpftime_nostd_panic_forbidden() -> !;
    fn snprintf(buf: *mut u8, size: usize, fmt: Args, ...) -> i32;
    fn getpid() -> i32;
    fn pthread_self() -> usize;
    fn sched_yield() -> i32;
    static process_attach_callbacks_suppressed: AtomicBool;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    fn bpftime_rs_clock(id: i32) -> u64;
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);

    fn bpftime_with_shm_lock(apply: unsafe extern "C" fn(Args) -> i32, data: Args) -> i32;
    fn bpftime_shm_open_status(sink: *mut Args) -> i32;
    fn bpftime_destroy_global_shm();
    fn bpftime_global_shm_is_initialized() -> bool;
    fn bpftime_agent_pid(pid: i32, add: bool) -> bool;
    fn bpftime_attach_ctx_create() -> Ptr;
    fn bpftime_ctx_destroy(ctx: Ptr);
    fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32;
    fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32;
    #[cfg(feature = "uprobe")]
    static bpftime_uprobe_factory: unsafe extern "C" fn(Ptr) -> Ptr;
    #[cfg(feature = "inline-hook")]
    fn bpftime_inline_hook_register(ctx: Ptr) -> i32;
    #[cfg(feature = "cuda")]
    static bpftime_cuda_factory: unsafe extern "C" fn(Ptr) -> Ptr;
    #[cfg(feature = "rocm")]
    static bpftime_rocm_factory: unsafe extern "C" fn(Ptr) -> Ptr;
}

#[cfg(target_os = "linux")]
extern "C" {
    static bpftime_trace_factory: unsafe extern "C" fn(Ptr) -> Ptr;
    #[cfg(feature = "gum")]
    fn gum_memory_query_protection(address: Ptr, protection: &mut i32) -> i32;
    #[cfg(all(target_arch = "aarch64", feature = "gum"))]
    fn gum_module_registry_obtain() -> Ptr;
    fn bpftime_trace_publish(trace: Ptr);
    fn bpftime_trace_end();
    fn install_syscall_hook(hook: Ptr);
}

#[cfg(not(target_os = "linux"))]
fn start_agent_ipc() {}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { __bpftime_nostd_panic_forbidden() }
}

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
        let clock = || bpftime_rs_clock(if cfg!(target_os = "macos") { 6 } else { 1 });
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
            if !PRELOAD_CTX.load(Acquire).is_null() && bpftime_global_shm_is_initialized() {
                bpftime_agent_pid(getpid(), false);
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
    let rc = bpftime_attach_ctx_destroy_all(ctx);
    if rc == 0 {
        bpftime_agent_pid(getpid(), false);
    }
    rc
}

unsafe extern "C" fn attach(data: Args) -> i32 {
    let ctx = PRELOAD_CTX.load(Acquire);
    if !ctx.is_null() {
        parse_injected_args(data, true);
        return match detach(ctx) {
            0 => arm(ctx),
            rc => rc,
        };
    }
    let mut sink = null();
    let rc = bpftime_shm_open_status(&mut sink);
    if rc != 0 {
        return rc;
    }
    configure_logger(sink);
    parse_injected_args(data, true);
    let ctx = bpftime_attach_ctx_create();
    if !ctx.is_null() {
        PRELOAD_CTX.store(ctx, Release);
        if initialize(ctx) {
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
            return 0;
        }
        PRELOAD_CTX.store(null_mut(), Release);
        bpftime_ctx_destroy(ctx);
    }
    bpftime_destroy_global_shm();
    INVALID
}

unsafe fn initialize(ctx: Ptr) -> bool {
    #[cfg(target_os = "linux")]
    let trace = bpftime_trace_factory(ctx);
    #[cfg(target_os = "linux")]
    if trace.is_null() {
        return false;
    }
    #[cfg(feature = "inline-hook")]
    if bpftime_inline_hook_register(ctx) < 0 {
        return false;
    }
    let factories: &[unsafe extern "C" fn(Ptr) -> Ptr] = &[
        #[cfg(feature = "uprobe")]
        bpftime_uprobe_factory,
        #[cfg(feature = "cuda")]
        bpftime_cuda_factory,
        #[cfg(feature = "rocm")]
        bpftime_rocm_factory,
    ];
    if !factories.iter().all(|f| !f(ctx).is_null()) || arm(ctx) != 0 {
        return false;
    }
    // Probe PROCMAP_QUERY before late attachment can leak ENOTTY on older kernels.
    #[cfg(all(target_os = "linux", feature = "gum"))]
    {
        gum_memory_query_protection(ctx, &mut 0);
        #[cfg(target_arch = "aarch64")]
        gum_module_registry_obtain();
    }
    #[cfg(target_os = "linux")]
    bpftime_trace_publish(trace);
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
    bpftime_log_emit(level, line.as_ptr(), line.len());
}

unsafe fn arm(ctx: Ptr) -> i32 {
    let rc = attach_handlers(ctx);
    let pid = getpid();
    if rc < 0 || !bpftime_agent_pid(pid, true) {
        bpftime_attach_ctx_destroy_all(ctx);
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
            REFRESH => bpftime_with_shm_lock(attach, data),
            DETACH => detach(ctx),
            LATE if active_here() => bpftime_attach_ctx_attach_uninstantiated(ctx),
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
    configure_logger(null());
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
            let rc = bpftime_with_shm_lock(attach, data);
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

#[cfg(any(not(test), feature = "rocm"))]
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
        install_syscall_hook(hook);
        start_agent(c"".as_ptr(), &mut 0);
    }
}

#[cfg(feature = "cuda")]
#[no_mangle]
unsafe extern "C" fn __cudaRegisterFatBinary(fatbin: Ptr) -> Ptr {
    extern "C" {
        fn dlsym(handle: Ptr, name: Args) -> Ptr;
    }
    let orig = dlsym(usize::MAX as Ptr, c"__cudaRegisterFatBinary".as_ptr());
    if orig.is_null() {
        return null_mut();
    }
    core::mem::transmute::<Ptr, unsafe extern "C" fn(Ptr) -> Ptr>(orig)(fatbin)
}

#[cfg(feature = "rocm")]
#[no_mangle]
unsafe extern "C" fn rocprofiler_configure(version: u32, _: Args, _: u32, client: Ptr) -> Ptr {
    extern "C" {
        fn getenv(key: Args) -> Args;
        fn configure_rocm_profiler(
            v: u32,
            client: Ptr,
            init: extern "C" fn() -> bool,
            fini: extern "C" fn(),
        ) -> Ptr;
    }
    extern "C" fn init() -> bool {
        if state() == IDLE {
            unsafe { start_preload() }
        }
        matches!(state(), READY | UPDATING)
    }
    extern "C" fn fini() {
        unsafe {
            update_session(DETACH, null());
        }
    }
    let flag = getenv(c"BPFTIME_ROCM_ATTACH".as_ptr());
    if flag.is_null() || CStr::from_ptr(flag) != c"1" {
        return null_mut();
    }
    configure_logger(null());
    configure_rocm_profiler(version, client, init, fini)
}
