// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Preload-only entry points. Neither the constructor nor the libc
//! interposer belongs in executables that only use the log consumer.
use super::*;
use core::sync::atomic::Ordering::*;

fn arm(refresh: bool) {
    let enabled = || bpftime_runtime::env(c"BPFTIME_GO_SECCOMP", |v| v.is_some());
    return_if!(!enabled());
    // A single install claim protects both the config refresh and startup.
    let claim = LISTENER.compare_exchange(0, seccomp_notifier::STARTING, AcqRel, Acquire);
    return_if!(claim.is_err());
    refresh.then(|| unsafe { bootstrap(&mut *agent_config().cast_mut()) });
    if context::active() {
        // Complete SHM startup before any worker can re-enter dispatch.
        seccomp_notifier::install();
    } else {
        LISTENER.store(1, Release);
        message(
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

/// # Safety
/// `resident`, when non-null, must be writable as an `i32`.
#[no_mangle]
unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
    if let Some(flag) = unsafe { resident.as_mut() } {
        *flag = 1
    }
    arm(true)
}

bpftime_attach_common::preload_main!(bpftime_attach_common::linux::dlsym, before = constructor());
