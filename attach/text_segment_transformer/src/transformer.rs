// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use bpftime_attach_common::linux::{self, dlmopen, dlopen, dlsym, getenv};
use bpftime_attach_common::{preload_main, syscall_entry, Addr, Str};
use bpftime_runtime::*;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};
use core::{ffi::*, mem::transmute};

#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod x86;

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

// Ordinary calls can use the same kernel ABI as the other Linux backends.
#[cfg(target_arch = "x86_64")]
syscall_entry! {
    #[no_mangle]
    call_orig_syscall(call) {
        let [nr, a, b, c, d, e, f, ..] = call;
        unsafe { linux::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
    }
}

// Zero-initialized in .bss; null resolves lazily to call_orig_syscall on x86_64.
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

// Retain the existing LP64 exports for consumers of the original header.
#[export_name = "_ZN7bpftime13get_call_hookEv"]
extern "C" fn get_call_hook() -> Addr {
    let hook = HOOK.load(Acquire);
    #[cfg(target_arch = "x86_64")]
    return_if!(hook.is_null(), call_orig_syscall as Addr);
    hook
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

syscall_entry! {
    #[no_mangle]
    syscall_hooker_cxx(call) {
        unsafe { linux::invoke(get_call_hook().cast(), &call) }
    }
}

preload_main!(dlsym, main = MAIN, |_| false, unsafe {
    bpftime_agent_main(c"".as_ptr(), &mut 0)
});

fn log(level: i32, message: &[u8]) {
    if env(c"BPFTIME_LOG_OUTPUT", |v| v.is_some_and(|b| !b.is_empty())) {
        unsafe { log_emit(level, message) };
    }
}

fn agent_so() -> Option<&'static CStr> {
    let path = unsafe { getenv(c"AGENT_SO".as_ptr()) };
    (!path.is_null()).then(|| unsafe { CStr::from_ptr(path) })
}

fn init_agent(fallback: Option<&CStr>) {
    let path = some_or_return!(agent_so().or(fallback), log(4, b"Missing AGENT_SO"));
    // Preload must share libc with the host to preserve its pthread key slots.
    let injected = MAIN.load(Acquire).is_null();
    let handle = if injected && env(c"BPFTIME_AGENT_USE_DLOPEN", |v| v.is_none()) {
        unsafe { dlmopen(-1, path.as_ptr(), 2) } // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
    } else {
        unsafe { dlopen(path.as_ptr(), 2) }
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
    if env(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER", |v| v.is_some()) {
        log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
    } else {
        #[cfg(target_arch = "x86_64")]
        return_if!(unsafe { x86::setup_syscall_tracer() });
        log(4, b"Syscall tracing unavailable");
    }
}

/// # Safety
/// If non-null, `data` must point to a valid NUL-terminated library path string and
/// `resident` must be writable.
#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: *mut i32) {
    if !resident.is_null() {
        unsafe { resident.write(1) };
    }
    let fallback = (!data.is_null()).then(|| unsafe { CStr::from_ptr(data) });
    init_agent(fallback.filter(|s| !s.is_empty()));
}
