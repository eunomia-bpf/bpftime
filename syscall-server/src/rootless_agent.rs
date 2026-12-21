// SPDX-License-Identifier: MIT
//! Preload-only entry points. Neither the constructor nor the libc
//! interposer belongs in executables that only use the log consumer.
use super::*;
use core::sync::atomic::{AtomicBool, Ordering::*};

unsafe extern "C" {
    fn bpftime_syscall_server_prewarm() -> i32;
    fn bpftime_rs_bootstrap_config(config: Ptr);
    fn dlsym(handle: Ptr, symbol: Name) -> Ptr;
}
static ARMED: AtomicBool = AtomicBool::new(false);

unsafe fn arm(refresh: bool) {
    if !refresh && getenv(c"BPFTIME_GO_SECCOMP".as_ptr()).is_null() {
        return;
    }
    if ARMED.swap(true, AcqRel) {
        return;
    }
    if refresh {
        bpftime_rs_bootstrap_config(utils::agent_config().cast_mut().cast());
        if getenv(c"BPFTIME_GO_SECCOMP".as_ptr()).is_null() {
            ARMED.store(false, Release);
            return;
        }
    }
    // Complete SHM startup before any worker can re-enter the dispatch path.
    if bpftime_syscall_server_prewarm() == 0 {
        seccomp_notifier::install();
    } else {
        log_output::message(
            4,
            b"rootless: syscall server prewarm failed; skipping seccomp",
        );
    }
}

#[used]
#[link_section = ".init_array"]
static INIT: extern "C" fn() = constructor;
extern "C" fn constructor() {
    unsafe { arm(false) }
}

#[no_mangle]
unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
    if let Some(flag) = resident.as_mut() {
        *flag = 1
    }
    arm(true)
}

type Start = unsafe extern "C" fn(Ptr, i32, Ptr, Ptr, Ptr, Ptr, Ptr) -> i32;
#[no_mangle]
unsafe extern "C" fn __libc_start_main(
    main: Ptr,
    argc: i32,
    argv: Ptr,
    init: Ptr,
    fini: Ptr,
    rtld_fini: Ptr,
    end: Ptr,
) -> i32 {
    let next = dlsym((-1isize) as Ptr, c"__libc_start_main".as_ptr());
    if next.is_null() {
        return -1;
    }
    arm(false);
    core::mem::transmute::<Ptr, Start>(next)(main, argc, argv, init, fini, rtld_fini, end)
}
