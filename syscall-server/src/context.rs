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
const EPERM: i32 = -1;
pub(super) const EACCES: i32 = -13;

fn pick_map_file(
    f: maps::File,
    root: Result<maps::File, i32>,
    stat: impl FnOnce() -> Option<maps::File>,
) -> Option<bool> {
    let local = matches!(root, Err(EPERM | EACCES));
    let st = if local { stat()? } else { root.ok()? };
    // A known inode takes precedence across mount namespaces.
    return_if!(f[0] != 0, (st[0] == f[0]).then_some(local));
    (st[1..] == f[1..]).then_some(local)
}

// Keep the logical name for readlink and probes, and the accessible path for open/stat.
pub(super) fn resolve_map_files(
    (pid, r): maps::Link,
    [log, p]: &mut [Path; 2],
) -> Option<(&CStr, &CStr)> {
    let mut digits = core::fmt::NumBuffer::new();
    let pid = utils::decimal(u32::try_from(pid).ok()?, &mut digits);
    let base = join(p, &[b"/proc/", pid])?;
    join(p.get_mut(base..)?, &[b"/maps"])?;
    let fd = open_cstr(cstr(p)?, 0, 0).ok()?;
    let file = maps::scan_range(r, log, |buf| fd.read(buf).unwrap_or(0))?;
    let name = cstr(log)?;
    join(p.get_mut(base..)?, &[b"/root", name.to_bytes()])?;
    let st = |q| stat(AT_FDCWD as i32, q, 0).map(|s| linux::stat_id(&s));
    let root = cstr(p)?;
    let local = pick_map_file(file, st(root), || st(name).ok())?;
    Some((name, if local { name } else { root }))
}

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

#[test]
fn exact_links_and_file_identity() {
    assert_eq!(
        maps::link(b"/proc/1234/map_files/7f0000-7f1000"),
        Some((1234, (0x7f0000, 0x7f1000)))
    );
    assert!(maps::link(b"/proc/1/map_files/0-1").is_some());
    for s in [
        "",
        "/proc/0/map_files/1-2",
        "/proc/1/map_files/2-1",
        "/proc/1/map_files/1-1",
        "/proc/1/map_files/1-2/trailer",
        "/proc/abc/map_files/1-2",
        "/proc/1/maps/1-2",
    ] {
        assert!(maps::link(s.as_bytes()).is_none());
    }
    let choose = |rc, dev, ino, want| {
        let st = [ino, dev, 0];
        let root = if rc == 0 { Ok(st) } else { Err(rc) };
        pick_map_file([want, 1, 0], root, || Some(st))
    };
    for dev in [1, 2] {
        assert_eq!(choose(0, dev, 42, 42), Some(false));
        for err in [EPERM, EACCES] {
            assert_eq!(choose(err, dev, 42, 42), Some(true))
        }
    }
    assert_eq!(choose(EACCES, 1, 43, 42), None);
    assert_eq!(choose(-2, 1, 42, 42), None);
    assert_eq!(choose(0, 1, 99, 0), Some(false));
    assert_eq!(choose(EPERM, 2, 99, 0), None);
}
