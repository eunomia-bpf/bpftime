// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Preload-only entry points. Neither the constructor nor the libc
//! interposer belongs in executables that only use the log consumer.
use super::*;
use core::sync::atomic::{AtomicBool, Ordering::*};

static ARMED: AtomicBool = AtomicBool::new(false);

fn arm(refresh: bool) {
    use seccomp_notifier::enabled;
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

bpftime_attach_common::preload_main!(context::dlsym, before = arm(false));
