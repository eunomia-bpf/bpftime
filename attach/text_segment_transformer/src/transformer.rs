// SPDX-License-Identifier: MIT
use crate::{Addr, Str};
use core::mem::transmute;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod x86;

type Main = unsafe extern "C" fn(i32, *mut Str, *mut Str) -> i32;
type Start = unsafe extern "C" fn(Main, i32, *mut Str, Addr, Addr, Addr, Addr) -> i32;
type Hook = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64;

extern "C" {
    fn getenv(name: Str) -> Str;
    fn dlsym(handle: Addr, name: Str) -> Addr;
    fn dlopen(name: Str, flags: i32) -> Addr;
    fn dlmopen(ns: isize, name: Str, flags: i32) -> Addr;
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
    #[cfg(target_arch = "x86_64")]
    fn call_orig_syscall();
}

// Keep the two exported TLS slots even on architectures without a trampoline.
core::arch::global_asm!(
    r#"
    .pushsection .tbss,"awT",@nobits
    .balign 8
    .globl bpftime_vfork_return_ip, bpftime_syscall_dispatch_active
    .type bpftime_vfork_return_ip,@tls_object
    .type bpftime_syscall_dispatch_active,@tls_object
    .size bpftime_vfork_return_ip,8
    .size bpftime_syscall_dispatch_active,4
    bpftime_vfork_return_ip: .zero 8
    bpftime_syscall_dispatch_active: .zero 4
    .popsection
"#
);

static MAIN: AtomicPtr<core::ffi::c_void> = AtomicPtr::new(null_mut());
#[cfg(target_arch = "x86_64")]
static HOOK: AtomicPtr<core::ffi::c_void> = AtomicPtr::new(call_orig_syscall as Addr);
#[cfg(not(target_arch = "x86_64"))]
static HOOK: AtomicPtr<core::ffi::c_void> = AtomicPtr::new(null_mut());

// Retain the existing LP64 exports for consumers of the original header.
#[export_name = "_ZN7bpftime13get_call_hookEv"]
extern "C" fn get_call_hook() -> Addr {
    HOOK.load(Acquire)
}

#[export_name = "_ZN7bpftime13set_call_hookEPFlllllllllllE"]
extern "C" fn set_call_hook(hook: Addr) {
    HOOK.store(hook, Release);
}

#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
unsafe extern "C" fn setup_syscall_tracer() -> bool {
    #[cfg(target_arch = "x86_64")]
    return x86::setup(getenv(c"AGENT_SO".as_ptr()));
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[no_mangle]
unsafe extern "C" fn syscall_hooker_cxx(
    nr: i64,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    e: i64,
    f: i64,
    ip: i64,
    sp: i64,
    bp: i64,
) -> i64 {
    let hook = get_call_hook();
    if hook.is_null() {
        return -38; // ENOSYS on architectures without a trampoline
    }
    transmute::<Addr, Hook>(hook)(nr, a, b, c, d, e, f, ip, sp, bp)
}

#[no_mangle]
unsafe extern "C" fn __libc_start_main(
    main: Main,
    argc: i32,
    argv: *mut Str,
    init: Addr,
    fini: Addr,
    rtld_fini: Addr,
    stack: Addr,
) -> i32 {
    MAIN.store(main as Addr, Release);
    let next = dlsym(-1isize as Addr, c"__libc_start_main".as_ptr());
    transmute::<Addr, Start>(next)(
        bpftime_hooked_main,
        argc,
        argv,
        init,
        fini,
        rtld_fini,
        stack,
    )
}

#[no_mangle]
unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: *mut Str, envp: *mut Str) -> i32 {
    bpftime_agent_main(c"".as_ptr(), &mut 0);
    transmute::<Addr, Main>(MAIN.load(Acquire))(argc, argv, envp)
}

unsafe fn log(level: i32, message: &[u8]) {
    if getenv(c"BPFTIME_LOG_OUTPUT".as_ptr())
        .as_ref()
        .is_some_and(|&b| b != 0)
    {
        bpftime_log_emit(level, message.as_ptr(), message.len());
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: *mut i32) {
    *resident = 1;
    let mut path = getenv(c"AGENT_SO".as_ptr());
    if path.is_null() {
        if data.is_null() || *data == 0 {
            return log(4, b"Missing AGENT_SO");
        }
        path = data;
    }
    // Preload must share libc with the host to preserve its pthread key slots.
    let injected = MAIN.load(Acquire).is_null();
    let handle = if injected && getenv(c"BPFTIME_AGENT_USE_DLOPEN".as_ptr()).is_null() {
        dlmopen(-1, path, 2) // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
    } else {
        dlopen(path, 2)
    };
    if handle.is_null() {
        return log(4, b"Failed to open agent");
    }
    if let Some(flag) = dlsym(handle, c"injected_with_frida".as_ptr())
        .cast::<AtomicBool>()
        .as_ref()
    {
        flag.store(injected, Release);
    }
    let setup = dlsym(handle, c"_bpftime__setup_syscall_trace_callback".as_ptr());
    let mut hook = get_call_hook();
    if setup.is_null() {
        hook = dlsym(
            handle,
            c"bpftime_syscall_server__dispatch_raw_syscall".as_ptr(),
        );
        if hook.is_null() {
            return log(5, b"No syscall callback entry point");
        }
    } else {
        transmute::<Addr, unsafe extern "C" fn(*mut Addr)>(setup)(&mut hook);
    }
    set_call_hook(hook);
    if !getenv(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER".as_ptr()).is_null() {
        log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
    } else if !setup_syscall_tracer() {
        log(4, b"Syscall tracing unavailable");
    }
}
