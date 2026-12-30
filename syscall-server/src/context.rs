// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(unsafe_code))]
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
// Preserve negative kernel error codes at the raw dispatch boundary.
#[cfg(all(test, native_tests))]
use bpftime_runtime::linux::ENOMEM;
use bpftime_runtime::linux::{EEXIST, ENOENT};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::*};
use core::{ffi::c_void, ptr::null_mut};
type Ptr = *mut c_void;

// Keep the kernel field order, C alignment, and plain-data ABI for every syscall attribute.
pub(crate) trait PlainAttr: Copy {}
macro_rules! syscall_attrs {
    ($($vis:vis $name:ident { $($fv:vis $f:ident: $t:ty),* $(,)? })*) => {$(
        #[repr(C)] #[derive(Clone, Copy, Default)] $vis struct $name { $($fv $f: $t),* }
        impl crate::context::PlainAttr for $name {}
    )*};
}

#[macro_use]
pub(super) mod hooks;
mod bpf;
pub(super) mod fd;
mod perf;

use hooks::{Call, PerfAttr};

const EFAULT: i32 = sys::EFAULT as i32;
const ENOSYS: i32 = sys::ENOSYS as i32;
// init_once uses 0 for idle, -pid for setup, 1 for disabled and 2 for ready.
static STATE: AtomicU32 = AtomicU32::new(0);
static KERNEL: AtomicBool = AtomicBool::new(false);
// Zero means unowned; Linux PIDs are strictly positive.
static OWNER: AtomicI32 = AtomicI32::new(0);

fn kernel() -> bool {
    KERNEL.load(Relaxed)
}
#[cfg(any(all(not(test), feature = "preload"), all(test, native_tests)))]
fn edge(rc: i64) -> i64 {
    return_if!((-4095..0).contains(&rc), posix(rc as i32) as i64);
    rc
}

extern "C" fn disable() {
    STATE.store(1, Release);
    #[cfg(linux_sampler)]
    if let Some(sampler) = perf::sampler(false) {
        sampler.finish();
    }
    // Remove the PID even if exit interrupts a poll; SHM persists until next startup.
    let pid = OWNER.swap(0, AcqRel);
    return_if!(pid != getpid());
    log_output::drain(true);
    leave_shm(pid, true);
}

// Both setup phases bypass recursive calls on the initializing thread.
// Nested re-entry on the initializing thread returns false immediately;
// concurrent callers wait until initialization settles.
fn start(state: &AtomicU32, setup: impl FnOnce() -> bool) -> bool {
    // Use the native thread identity even when no helper slot is available.
    static STARTER: AtomicI32 = AtomicI32::new(0);
    let recursive = || STARTER.load(Acquire) == linux::tid();
    init_once(state, recursive, || {
        STARTER.store(linux::tid(), Release);
        let ready = setup();
        STARTER.store(0, Release);
        ready
    })
}

fn init() -> bool {
    start(&STATE, || hooks::init_process(disable))
}

fn active() -> bool {
    static SHM: AtomicU32 = AtomicU32::new(0);
    let open = || {
        return_if!(STATE.load(Acquire) != 2, false);
        let pid = getpid();
        // Startup diagnostics belong to this process even if opening SHM fails.
        OWNER.store(pid, Release);
        return_if!(hooks::initialize(pid).is_some(), true);
        disable();
        false
    };
    return_if!(!init() || !start(&SHM, open), false);
    let can_drain = log_output::ENABLED.load(Acquire) && getpid() == OWNER.load(Acquire);
    if can_drain {
        log_output::drain(false);
    }
    true
}

#[cfg(all(test, native_tests))]
use hooks::{fopen, mmap, munmap, MAP_FAILED, NEXT};
#[cfg(all(test, native_tests))]
#[allow(unsafe_code)]
pub(crate) mod tests;
