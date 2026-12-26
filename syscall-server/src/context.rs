// SPDX-License-Identifier: MIT
//! One context per process. Handler results use the kernel convention until
//! the caller selects a POSIX entry point or the raw notification interface.
use super::*;
#[cfg(all(test, native_tests))]
use bpftime_attach_common::linux::ENOMEM;
use bpftime_attach_common::linux::{MappedRegion, EEXIST};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering::*};

macro_rules! syscall_attrs {
    ($($vis:vis $name:ident { $($f:ident: $t:ty),* $(,)? })*) => {$(
        #[repr(C)]
        #[derive(Default)]
        $vis struct $name { $($vis $f: $t),* }
    )*};
}
mod bpf;
pub(super) mod fd;
pub(super) mod hooks;

const NEXT: Ptr = (-1isize) as Ptr;
const EFAULT: i32 = 14;
const ENOSYS: i32 = 38;
const MAP_FAILED: Ptr = (-1isize) as Ptr;
static STATE: AtomicU32 = AtomicU32::new(0);
static KERNEL: AtomicBool = AtomicBool::new(false);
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
    hooks::sampler(false).inspect(|s| s.finish());
    let pid = OWNER.swap(0, AcqRel);
    return_if!(pid != getpid());
    log_output::drain(true);
    leave_shm(pid, true);
}

// Nested re-entry on the initializing thread returns false immediately;
// concurrent callers wait until initialization settles.
fn start(state: &AtomicU32, setup: impl FnOnce() -> bool) -> bool {
    static STARTER: AtomicUsize = AtomicUsize::new(0);
    let recursive = || STARTER.load(Acquire) == pthread_self();
    init_once(state, recursive, || {
        STARTER.store(pthread_self(), Release);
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
        OWNER.store(pid, Release);
        return_if!(utils::initialize(pid).is_some(), true);
        disable();
        false
    };
    return_if!(!init() || !start(&SHM, open), false);
    let can_drain = log_output::ENABLED.load(Acquire) && getpid() == OWNER.load(Acquire);
    can_drain.then(|| log_output::drain(false));
    true
}

fn buffer(len: usize) -> Result<Option<MappedRegion>, i32> {
    (len != 0).then(|| MappedRegion::writable(len)).transpose()
}

#[cfg(all(test, native_tests))]
use hooks::{fopen, mmap, munmap};
#[cfg(all(test, native_tests))]
#[allow(unsafe_code)]
pub(crate) mod tests;
