// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// No Rust reference into a callback survives its invocation.
pub use super::syscall_table::{parse, synthetic};
use super::syscall_table::{Probe, DEFAULT};
use super::syscall_trace::{EXEC_EVENT, EXIT_EVENT};
use super::{Addr, Str};
use bpftime_attach_base::{enter, release};
pub use bpftime_attach_common::linux::Hook;
use bpftime_attach_common::linux::{self, OwnedFd};
use bpftime_attach_common::syscall_entry;
use bpftime_runtime::{
    bpftime_backend, bpftime_callback_state, return_if, Dispatch, Ops, Override, Points, Run,
};
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::*};
use core::{cell::Cell, ffi::CStr, ptr::null_mut};

// CLONE_VM | CLONE_SETTLS can return in a child with its own TLS.
// Look up the current thread's state separately for each phase and on drop.
pub(super) struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(state) = unsafe { bpftime_callback_state().as_mut() } {
            state.depth = 0;
        }
    }
}

pub(super) struct Link(Run, Addr);
impl Link {
    pub fn run<T>(&self, data: &mut [T]) {
        unsafe { (self.0)(self.1, data.as_mut_ptr().cast(), size_of_val(data), &mut 0) };
    }
}

const CAPACITY: usize = 1024;
pub struct Trace {
    points: Points<usize>,
    events: [AtomicPtr<Dispatch>; EXIT_EVENT + 3],
    used: AtomicUsize,
}

// The trampoline can outlive the instance. Clearing CURRENT on teardown
// leaves the last original syscall available for subsequent calls.
static CURRENT: AtomicPtr<Trace> = AtomicPtr::new(null_mut());
static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(null_mut());

// A delayed syscall may still hold a dispatch head. Keep these bounded
// targets for the life of the process, just as for delayed trap returns.
static INSTANCE: Trace = unsafe { core::mem::zeroed() };
/// # Safety
/// Serialize initialization and teardown of the process-wide trace.
pub unsafe fn bpftime_trace_start() {
    CURRENT.store((&raw const INSTANCE).cast_mut(), Release);
    INSTANCE.lifecycle(EXEC_EVENT);
}

/// # Safety
/// The context must be live and exclusively owned during registration.
pub unsafe fn bpftime_trace_register(ctx: Addr) -> i32 {
    let t = (&raw const INSTANCE).cast_mut().cast();
    let ops = Ops {
        attach: Some(bpftime_trace_arm),
        detach: Some(bpftime_trace_detach),
        parse: Some(bpftime_trace_event),
        free: Some(release),
        mapped: None,
        destroy: Some(release),
        signal: false,
        helpers: None,
        stack: None,
    };
    // A linked device factory can already own kprobe and kretprobe.
    let free = bpftime_backend(ctx, 8).is_null();
    unsafe { ops.install(ctx, if free { &[2, 8, 9] } else { &[2] }, t, Some(|| {})) }
}

// The private event is an opaque word, never dereferenced as a pointer.
unsafe extern "C" fn bpftime_trace_event(_: Addr, s: Str, out: *mut Addr) -> i32 {
    let probe = parse(unsafe { CStr::from_ptr(s) }.to_str().unwrap_or(""));
    let word = probe.unwrap_or(DEFAULT).word();
    unsafe { out.write(core::ptr::without_provenance_mut(word)) };
    probe.err().unwrap_or(0)
}
unsafe extern "C" fn bpftime_trace_arm(_: Addr, f: Run, p: Addr, e: Addr, k: i32) -> i32 {
    unsafe { INSTANCE.attach(k, Probe::from_word(e.addr()), (f, p)) }
}
extern "C" fn bpftime_trace_detach(_: Addr, id: i32) -> i32 {
    INSTANCE.detach(id)
}

extern "C" {
    fn __errno_location() -> *mut Cell<i32>;
}

// On Linux ARM, 0x10000 is O_DIRECT.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: i32 = 0x4000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: i32 = 0x10000;

pub fn tracefs_available() -> bool {
    OwnedFd::open(c"/sys/kernel/tracing/events/syscalls", O_DIRECTORY).is_some()
}

pub fn read_id(path: &CStr, real: bool) -> Option<i32> {
    if !real {
        // lookup() always builds the canonical /sys/kernel/tracing path.
        let hash = path.to_bytes().iter().fold(2166136261u32, |h, &byte| {
            (h ^ u32::from(byte)).wrapping_mul(16777619)
        });
        return Some(1024 + (hash % 100_000_000) as i32);
    }
    let mut buf = [0; 16];
    let n = OwnedFd::open(path, 0)?.read(&mut buf);
    let text = core::str::from_utf8(buf.get(..n)?).ok()?;
    text.trim_ascii().parse().ok().filter(|&id| id >= 0)
}

pub use bpftime_attach_common::sys::tid;

pub fn preserve_errno(run: impl FnOnce() -> i64) -> i64 {
    let saved = unsafe { (*__errno_location()).get() };
    let ret = run();
    unsafe { (*__errno_location()).set(saved) };
    ret
}

impl Guard {
    pub fn with_override(&self, run: impl FnOnce()) -> Option<i64> {
        let mut value = None;
        let state = bpftime_callback_state();
        return_if!(state.is_null(), None);
        let slot = unsafe { &*(&raw mut (*state).override_cb).cast::<Cell<Override>>() };
        let old = slot.replace(Override::capture(&mut value));
        run();
        slot.set(old);
        value.map(|v| v as i64)
    }
}
impl Trace {
    pub(super) fn begin(&self, active: bool) -> Option<Guard> {
        active.then(|| unsafe { enter() })??;
        Some(Guard)
    }
    /// # Safety
    /// Serialize updates with the owner and keep callback data live through detach.
    pub unsafe fn attach(&self, kind: i32, probe: Probe, link: (Run, Addr)) -> i32 {
        let (key, abi) = match probe.channel(kind) {
            Ok(channel) => channel,
            Err(rc) => return rc,
        };
        return_if!(self.used.load(Relaxed) == CAPACITY, -linux::ENOSPC);
        let arm = |slot: &mut usize, d: &Dispatch, _: bool| {
            *slot = key;
            let ptr = core::ptr::from_ref(d).cast_mut();
            self.events[key].store(ptr, Release);
            if abi == 4 {
                self.events[EXIT_EVENT + 1 + (key & 1)].store(ptr, Release);
            }
            (0, false)
        };
        let id = unsafe {
            self.points
                .attach((null_mut(), key as i32), abi.into(), link, arm)
        };
        id.inspect(|_| {
            self.used.fetch_add(1, Relaxed);
        })
        .unwrap_or_else(|e| e)
    }
    fn detach(&self, id: i32) -> i32 {
        let rc = unsafe {
            self.points.detach(id, |key, abi, last| {
                if abi == 4 {
                    self.events[EXIT_EVENT + 1 + (*key & 1)].store(null_mut(), Release);
                }
                if last {
                    self.events[*key].store(null_mut(), Release);
                }
                0
            })
        };
        if rc == 0 {
            self.used.fetch_sub(1, Relaxed);
        }
        rc
    }
    pub(super) fn active(&self, key: usize) -> bool {
        self.events
            .get(key)
            .is_some_and(|s| !s.load(Acquire).is_null())
    }
    pub(super) fn visit(&self, key: usize, mut run: impl FnMut(Link, u8)) {
        if let Some(d) = unsafe { self.events.get(key).and_then(|s| s.load(Acquire).as_ref()) } {
            d.visit(|ty, f, data| {
                if key <= EXIT_EVENT || ty == 4 {
                    run(Link(f, data), ty as u8);
                }
            });
        }
    }
}

// The owner keeps the trace alive through dispatch and detach.
fn with_current<T>(run: impl FnOnce(Option<&Trace>) -> T) -> T {
    run(unsafe { CURRENT.load(Acquire).as_ref() })
}

syscall_entry! {
    #[no_mangle]
    syscall_callback(call) {
        with_current(|trace| {
            let orig = ORIGINAL.load(Acquire);
            let original = || unsafe { linux::invoke(orig, &call) };
            trace.map_or_else(original, |t| t.dispatch(&call, original))
        })
    }
}

#[test]
fn linux_open_flags() {
    assert_eq!(linux::O_CLOEXEC, 0x80000);
    let arm = cfg!(any(target_arch = "aarch64", target_arch = "arm"));
    assert_eq!(O_DIRECTORY, if arm { 0x4000 } else { 0x10000 });
}

pub fn bpftime_trace_end() {
    if let Some(t) = unsafe { CURRENT.swap(null_mut(), AcqRel).as_ref() } {
        t.lifecycle(EXIT_EVENT);
    }
}

// The preload hook may be installed before a session publishes its trace.
pub fn install_syscall_hook(hook: &mut Hook) {
    let orig = hook.map_or(null_mut(), |f| f as *mut ());
    ORIGINAL.store(orig, Release);
    *hook = Some(syscall_callback);
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
