// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Preload-only entry points. Neither the constructor nor the libc
//! interposer belongs in executables that only use the log consumer.
use super::*;
use core::sync::atomic::{AtomicBool, Ordering::*};

static ARMED: AtomicBool = AtomicBool::new(false);

fn arm(refresh: bool) {
    let enabled = || utils::present(c"BPFTIME_GO_SECCOMP");
    return_if!((!refresh && !enabled()) || ARMED.swap(true, AcqRel));
    if refresh {
        unsafe { bootstrap(&mut *agent_config().cast_mut()) };
        if !enabled() {
            ARMED.store(false, Release);
            return;
        }
    }
    // Complete SHM startup before any worker can re-enter the dispatch path.
    if context::active() {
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
    arm(false)
}

#[no_mangle]
unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
    if let Some(flag) = unsafe { resident.as_mut() } {
        *flag = 1
    }
    arm(true)
}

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
    let next = unsafe { context::dlsym(context::NEXT, c"__libc_start_main".as_ptr()) };
    let Some(start) = (unsafe { symbol!(next, (Ptr, i32, Ptr, Ptr, Ptr, Ptr, Ptr) -> i32) }) else {
        return -1;
    };
    arm(false);
    unsafe { start(main, argc, argv, init, fini, rtld_fini, end) }
}
