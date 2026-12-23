// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{Addr, Str};
use bpftime_runtime::*;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};
use core::{ffi::c_void, mem::transmute, ptr::null_mut};

#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod x86;
#[cfg(target_arch = "x86_64")]
use x86::setup_syscall_tracer;

type Main = unsafe extern "C" fn(i32, *mut Str, *mut Str) -> i32;
type Start = unsafe extern "C" fn(Main, i32, *mut Str, Addr, Addr, Addr, Addr) -> i32;

extern "C" {
    fn getenv(name: Str) -> Str;
    fn dlsym(handle: Addr, name: Str) -> Addr;
    fn dlopen(name: Str, flags: i32) -> Addr;
    fn dlmopen(ns: isize, name: Str, flags: i32) -> Addr;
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

static MAIN: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[cfg(target_arch = "x86_64")]
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(call_orig_syscall as Addr);
#[cfg(not(target_arch = "x86_64"))]
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

// Retain the existing LP64 exports for consumers of the original header.
#[export_name = "_ZN7bpftime13get_call_hookEv"]
extern "C" fn get_call_hook() -> Addr {
    HOOK.load(Acquire)
}

#[export_name = "_ZN7bpftime13set_call_hookEPFlllllllllllE"]
extern "C" fn set_call_hook(hook: Addr) {
    HOOK.store(hook, Release);
}

#[cfg(not(target_arch = "x86_64"))]
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
extern "C" fn setup_syscall_tracer() -> bool {
    false
}

bpftime_attach_common::syscall_entry! {
    #[no_mangle]
    syscall_hooker_cxx(call) {
        unsafe { bpftime_attach_common::linux::invoke(get_call_hook().cast(), &call) }
    }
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
    let next = unsafe { dlsym(-1isize as Addr, c"__libc_start_main".as_ptr()) };
    let start = unsafe { transmute::<Addr, Start>(next) };
    let entry: Main = bpftime_hooked_main;
    unsafe { start(entry, argc, argv, init, fini, rtld_fini, stack) }
}

#[no_mangle]
unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: *mut Str, envp: *mut Str) -> i32 {
    unsafe { bpftime_agent_main(c"".as_ptr(), &mut 0) };
    unsafe { transmute::<Addr, Main>(MAIN.load(Acquire))(argc, argv, envp) }
}

fn log(level: i32, message: &[u8]) {
    // The environment is stable during loader setup. Never retain its storage.
    unsafe {
        let output = getenv(c"BPFTIME_LOG_OUTPUT".as_ptr());
        if !output.is_null() && *output != 0 {
            log_emit(level, message);
        }
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: *mut i32) {
    unsafe { *resident = 1 };
    let path = match unsafe { getenv(c"AGENT_SO".as_ptr()) } {
        p if !p.is_null() => p,
        _ if !data.is_null() && (unsafe { *data }) != 0 => data,
        _ => return log(4, b"Missing AGENT_SO"),
    };
    // Preload must share libc with the host to preserve its pthread key slots.
    let injected = MAIN.load(Acquire).is_null();
    let handle = if injected && unsafe { getenv(c"BPFTIME_AGENT_USE_DLOPEN".as_ptr()) }.is_null() {
        unsafe { dlmopen(-1, path, 2) } // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
    } else {
        unsafe { dlopen(path, 2) }
    };
    if handle.is_null() {
        return log(4, b"Failed to open agent");
    }
    if let Some(flag) = unsafe {
        dlsym(handle, c"bpftime_agent_injected".as_ptr())
            .cast::<AtomicBool>()
            .as_ref()
    } {
        flag.store(injected, Release);
    }
    let setup = unsafe { dlsym(handle, c"_bpftime__setup_syscall_trace_callback".as_ptr()) };
    let mut hook = get_call_hook();
    if setup.is_null() {
        hook = unsafe {
            dlsym(
                handle,
                c"bpftime_syscall_server__dispatch_raw_syscall".as_ptr(),
            )
        };
        return_if!(hook.is_null(), log(5, b"No syscall callback entry point"));
    } else {
        unsafe { transmute::<Addr, unsafe extern "C" fn(*mut Addr)>(setup)(&mut hook) };
    }
    set_call_hook(hook);
    if !unsafe { getenv(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER".as_ptr()) }.is_null() {
        log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
    } else {
        #[cfg(target_arch = "x86_64")]
        let available = unsafe { setup_syscall_tracer() };
        #[cfg(not(target_arch = "x86_64"))]
        let available = setup_syscall_tracer();
        if !available {
            log(4, b"Syscall tracing unavailable");
        }
    }
}
