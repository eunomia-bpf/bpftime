// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// No Rust reference into a callback survives its invocation.
pub use super::syscall_table::{parse, read_id, synthetic, tracefs_available};
use super::syscall_table::{Probe, DEFAULT};
pub use super::syscall_trace::preserve_errno;
use super::syscall_trace::{EXEC_EVENT, EXIT_EVENT};
pub use bpftime_attach_common::linux::{tid, Hook};
use bpftime_attach_common::{linux, syscall_entry, Addr, Str};
use bpftime_runtime::*;
use core::sync::atomic::{AtomicPtr, Ordering::*};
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
pub(super) fn begin(active: bool) -> Option<Guard> {
    active.then(enter_callback)?.map(|_| Guard)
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
}

// The trampoline can outlive the instance. Clearing CURRENT on teardown
// leaves the last original syscall available for subsequent calls.
static CURRENT: AtomicPtr<Trace> = AtomicPtr::new(null_mut());
static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(null_mut());

// A delayed syscall may still hold a dispatch head. Keep these bounded
// targets in .bss for the life of the process, just as for delayed trap returns.
static INSTANCE: Trace = Trace::new();
/// # Safety
/// Serialize initialization and teardown of the process-wide trace.
pub unsafe fn bpftime_trace_start() {
    CURRENT.store((&raw const INSTANCE).cast_mut(), Release);
    INSTANCE.lifecycle(EXEC_EVENT);
}

fn trace_ops() -> Ops {
    Ops {
        attach: Some(bpftime_trace_arm),
        detach: Some(bpftime_trace_detach),
        parse: Some(bpftime_trace_event),
        ..Ops::default()
    }
}

/// # Safety
/// The context must be live and exclusively owned during registration.
pub unsafe fn bpftime_trace_register(ctx: Addr) -> i32 {
    // A linked device factory can already own kprobe and kretprobe.
    let free = bpftime_backend(ctx, 8).is_null();
    let t = (&raw const INSTANCE).cast_mut().cast();
    unsafe { trace_ops().install(ctx, if free { &[2, 8, 9] } else { &[2] }, t, Some(|| {})) }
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
    INSTANCE.remove(id)
}

pub(super) fn with_override(run: impl FnOnce()) -> Option<i64> {
    let mut value = None;
    let state = bpftime_callback_state();
    return_if!(state.is_null(), None);
    let slot = unsafe { &*(&raw mut (*state).override_cb).cast::<Cell<Override>>() };
    let old = slot.replace(Override::capture(&mut value));
    run();
    slot.set(old);
    value.map(|v| v as i64)
}
impl Trace {
    pub(crate) const fn new() -> Self {
        Self {
            points: Points::new(),
            events: [const { AtomicPtr::new(null_mut()) }; EXIT_EVENT + 3],
        }
    }
    fn route(&self, key: usize, abi: i32, ptr: *mut Dispatch, primary: bool) {
        if primary {
            self.events[key].store(ptr, Release);
        }
        if abi == 4 {
            self.events[EXIT_EVENT + 1 + (key & 1)].store(ptr, Release);
        }
    }
    /// # Safety
    /// Serialize updates with the owner and keep callback data live through detach.
    pub unsafe fn attach(&self, kind: i32, probe: Probe, link: (Run, Addr)) -> i32 {
        let (key, abi) = status!(probe.channel(kind));
        let full = unsafe { self.points.link_count() } >= CAPACITY;
        return_if!(full, -linux::ENOSPC);
        let arm = |slot: &mut usize, d: &Dispatch, _: Option<i32>| {
            *slot = key;
            self.route(key, abi.into(), core::ptr::from_ref(d).cast_mut(), true);
            (0, false)
        };
        let target = (null_mut(), key as i32);
        unsafe { self.points.attach(target, abi.into(), link, arm) }.unwrap_or_else(|e| e)
    }
    pub fn detach(&self, id: i32) -> i32 {
        with_attach_writer(|| self.remove(id)).unwrap_or(-linux::EBUSY)
    }
    fn remove(&self, id: i32) -> i32 {
        let disarm = |key: &mut usize, abi, last| {
            self.route(*key, abi, null_mut(), last);
            0
        };
        unsafe { self.points.detach(id, disarm) }
    }
    pub(super) fn event(&self, key: usize) -> Option<&Dispatch> {
        unsafe { self.events[key].load(Acquire).as_ref() }
    }
    pub(super) fn visit(&self, key: usize, mut run: impl FnMut(Link, u8)) {
        if let Some(d) = self.event(key) {
            d.visit(|ty, f, data| {
                if key <= EXIT_EVENT || ty == 4 {
                    run(Link(f, data), ty as u8);
                }
            });
        }
    }
}

// The owner keeps the trace alive through dispatch and detach.
syscall_entry! {
    #[no_mangle]
    syscall_callback(call) {
        let original = || unsafe { linux::invoke(ORIGINAL.load(Acquire), &call) };
        let trace = unsafe { CURRENT.load(Acquire).as_ref() };
        trace.map_or_else(original, |t| t.dispatch(&call, original))
    }
}

pub fn bpftime_trace_end() {
    if let Some(t) = unsafe { CURRENT.swap(null_mut(), AcqRel).as_ref() } {
        t.lifecycle(EXIT_EVENT);
    }
}

// The preload hook may be installed before a session publishes its trace.
pub fn install_syscall_hook(hook: &mut Hook) {
    ORIGINAL.store(hook.map_or(null_mut(), |f| f as *mut ()), Release);
    *hook = Some(syscall_callback);
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
