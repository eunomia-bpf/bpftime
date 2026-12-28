// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// No Rust reference into a callback survives its invocation.
use super::syscall_table::Probe;
pub use super::syscall_table::{parse, read_id, synthetic, tracefs_available};
use super::syscall_trace::{EXEC_EVENT, EXIT_EVENT};
pub use bpftime_attach_common::linux::{tid, Hook};
use bpftime_attach_common::{linux, syscall_entry, Addr};
use bpftime_runtime::*;
use core::ffi::CStr;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering::*};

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
pub fn trace() -> &'static Trace {
    &INSTANCE
}
pub fn bpftime_trace_start() {
    CURRENT.store((&raw const INSTANCE).cast_mut(), Release);
    INSTANCE.lifecycle(EXEC_EVENT);
}

impl Attach for Trace {
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        parse(arg.to_str().unwrap_or("")).map(Probe::word)
    }
    fn attach(
        &self,
        guard: &mut AttachGuard,
        cb: Callback,
        ev: usize,
        ty: i32,
    ) -> Result<i32, i32> {
        let (key, abi) = Probe::from_word(ev).channel(ty)?;
        return_if!(
            self.points.link_count(guard) >= CAPACITY,
            Err(-linux::ENOSPC)
        );
        self.points
            .attach(guard, (0, key as i32), abi.into(), cb, |slot, disp, _| {
                *slot = key;
                self.route(key, abi.into(), core::ptr::from_ref(disp).cast_mut(), true);
                (0, false)
            })
    }
    fn detach(&self, guard: &mut AttachGuard, id: i32) -> i32 {
        self.points.detach(guard, id, |key, abi, last| {
            self.route(*key, abi, null_mut(), last);
            0
        })
    }
    fn notify(&self, args: Option<&[u8]>, start: bool) {
        return_if!(args.is_some());
        if start {
            bpftime_trace_start();
        } else {
            bpftime_trace_end();
        }
    }
}

pub fn bpftime_trace_register(ctx: Addr) -> i32 {
    // A linked device factory can already own kprobe and kretprobe.
    let types: &[i32] = if has_backend(ctx, 8) {
        &[2]
    } else {
        &[2, 8, 9]
    };
    register_attach(ctx, types, &INSTANCE)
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
    pub fn attach(&self, kind: i32, probe: Probe, cb: Callback) -> i32 {
        with_attach_writer(|guard| {
            <Self as Attach>::attach(self, guard, cb, probe.word(), kind).unwrap_or_else(|err| err)
        })
        .unwrap_or(-linux::EBUSY)
    }
    pub fn detach(&self, id: i32) -> i32 {
        with_attach_writer(|guard| <Self as Attach>::detach(self, guard, id))
            .unwrap_or(-linux::EBUSY)
    }
    pub(super) fn event(&self, key: usize) -> Option<&Dispatch> {
        unsafe { self.events[key].load(Acquire).as_ref() }
    }
    pub(super) fn visit(&self, key: usize, mut run: impl FnMut(Callback, u8)) {
        if let Some(d) = self.event(key) {
            d.visit(|ty, cb| {
                if key <= EXIT_EVENT || ty == 4 {
                    run(cb, ty as u8);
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
