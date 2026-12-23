// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{Addr, Str};
use bpftime_runtime::*;
use core::ffi::{c_void, CStr};
use core::mem::transmute;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod x86;

type Args = *mut Str;
type Main = unsafe extern "C" fn(i32, Args, Args) -> i32;
type Start = unsafe extern "C" fn(Main, i32, Args, Addr, Addr, Addr, Addr) -> i32;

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
    argv: Args,
    init: Addr,
    fini: Addr,
    rtld_fini: Addr,
    stack: Addr,
) -> i32 {
    MAIN.store(main as Addr, Release);
    unsafe {
        let start: Start = transmute(dlsym(-1isize as Addr, c"__libc_start_main".as_ptr()));
        let entry: Main = bpftime_hooked_main;
        start(entry, argc, argv, init, fini, rtld_fini, stack)
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: Args, envp: Args) -> i32 {
    unsafe {
        bpftime_agent_main(c"".as_ptr(), &mut 0);
        transmute::<Addr, Main>(MAIN.load(Acquire))(argc, argv, envp)
    }
}

// The environment is stable during loader setup. Never retain its storage.
fn variable(name: &CStr) -> Str {
    unsafe { getenv(name.as_ptr()) }
}

fn log(level: i32, message: &[u8]) {
    let output = variable(c"BPFTIME_LOG_OUTPUT");
    if !output.is_null() && unsafe { *output } != 0 {
        unsafe { log_emit(level, message) };
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: *mut i32) {
    if !resident.is_null() {
        unsafe { resident.write(1) };
    }
    let path = match variable(c"AGENT_SO") {
        p if !p.is_null() => p,
        _ if !data.is_null() && unsafe { *data } != 0 => data,
        _ => return log(4, b"Missing AGENT_SO"),
    };
    // Preload must share libc with the host to preserve its pthread key slots.
    let injected = MAIN.load(Acquire).is_null();
    let handle = if injected && variable(c"BPFTIME_AGENT_USE_DLOPEN").is_null() {
        unsafe { dlmopen(-1, path, 2) } // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
    } else {
        unsafe { dlopen(path, 2) }
    };
    return_if!(handle.is_null(), log(4, b"Failed to open agent"));
    let symbol = |name: &CStr| unsafe { dlsym(handle, name.as_ptr()) };
    let flag = symbol(c"bpftime_agent_injected").cast::<AtomicBool>();
    if let Some(flag) = unsafe { flag.as_ref() } {
        flag.store(injected, Release);
    }
    let setup = symbol(c"_bpftime__setup_syscall_trace_callback");
    let mut hook = get_call_hook();
    if setup.is_null() {
        hook = symbol(c"bpftime_syscall_server__dispatch_raw_syscall");
        return_if!(hook.is_null(), log(5, b"No syscall callback entry point"));
    } else {
        unsafe { transmute::<Addr, unsafe extern "C" fn(&mut Addr)>(setup)(&mut hook) };
    }
    set_call_hook(hook);
    if !variable(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER").is_null() {
        log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
    } else {
        #[cfg(target_arch = "x86_64")]
        return_if!(unsafe { x86::setup_syscall_tracer() });
        log(4, b"Syscall tracing unavailable");
    }
}
