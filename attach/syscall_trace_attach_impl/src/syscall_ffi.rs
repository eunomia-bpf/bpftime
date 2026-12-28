// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
// No Rust reference into a callback survives its invocation.
use super::syscall_table::Probe;
pub use super::syscall_table::{parse, read_id, synthetic, tracefs_available};
use super::syscall_trace::{EXEC_EVENT, EXIT_EVENT};
pub use bpftime_attach_common::linux::{tid, Hook};
use bpftime_attach_common::{linux, syscall_entry, Addr};
use bpftime_runtime::*;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, Ordering::*};

const CAPACITY: usize = 1024;
pub struct Trace(pub(super) linux::SlotTable<{ EXIT_EVENT + 3 }, CAPACITY>);

// The trampoline can outlive the instance. Clearing ACTIVE on teardown
// leaves the last original syscall available for subsequent calls.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static ORIGINAL: linux::AtomicHook = linux::AtomicHook::empty();

// A delayed syscall may still hold a dispatch head. Keep these bounded
// targets in .bss for the life of the process, just as for delayed trap returns.
static INSTANCE: Trace = Trace::new();
pub fn trace() -> &'static Trace {
    &INSTANCE
}
pub fn bpftime_trace_start() {
    ACTIVE.store(true, Release);
    INSTANCE.lifecycle(EXEC_EVENT);
}

fn alias(key: usize, abi: i32) -> Option<usize> {
    (abi == 4).then_some(EXIT_EVENT + 1 + (key & 1))
}

impl Attach for Trace {
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        parse(arg.to_str().unwrap_or("")).map(Probe::word)
    }
    fn attach(&self, wr: &mut AttachGuard, cb: Callback, ev: usize, ty: i32) -> Result<i32, i32> {
        let (key, abi) = Probe::channel(ev, ty)?;
        self.0.attach(wr, (key, abi.into()), cb, alias)
    }
    fn detach(&self, guard: &mut AttachGuard, id: i32) -> i32 {
        self.0.detach(guard, id, alias)
    }
    fn notify(&self, args: Option<&[u8]>, start: bool) {
        match (args, start) {
            (None, true) => bpftime_trace_start(),
            (None, false) => bpftime_trace_end(),
            _ => {}
        }
    }
}

pub fn bpftime_trace_register(ctx: Addr) -> i32 {
    // A linked device factory can already own kprobe and kretprobe.
    let len = if has_backend(ctx, 8) { 1 } else { 3 };
    register_attach(ctx, &[2, 8, 9][..len], &INSTANCE)
}

impl Trace {
    pub(crate) const fn new() -> Self {
        Self(linux::SlotTable::empty())
    }
    pub fn attach(&self, kind: i32, probe: Probe, cb: Callback) -> i32 {
        let run = |wr: &mut AttachGuard| Attach::attach(self, wr, cb, probe.word(), kind);
        with_attach_writer(run).map_or(-linux::EBUSY, |res| res.unwrap_or_else(|err| err))
    }
    pub fn detach(&self, id: i32) -> i32 {
        with_attach_writer(|wr| Attach::detach(self, wr, id)).unwrap_or(-linux::EBUSY)
    }
    pub(super) fn visit(&self, key: usize, mut run: impl FnMut(Callback, u8)) {
        if let Some(disp) = self.0.get(key) {
            disp.visit(|ty, cb| _ = (key <= EXIT_EVENT || ty == 4).then(|| run(cb, ty as u8)));
        }
    }
}

// The owner keeps the trace alive through dispatch and detach.
syscall_entry! {
    #[allow(unsafe_code)]
    #[no_mangle]
    syscall_callback(call) {
        let original = || ORIGINAL.call(call);
        return_if!(!ACTIVE.load(Acquire), original());
        INSTANCE.dispatch(&call, original)
    }
}

pub fn bpftime_trace_end() {
    if ACTIVE.swap(false, AcqRel) {
        INSTANCE.lifecycle(EXIT_EVENT);
    }
}

// The preload hook may be installed before a session publishes its trace.
pub fn install_syscall_hook(hook: &mut Hook) {
    ORIGINAL.store(*hook);
    *hook = Some(syscall_callback);
}

#[cfg(test)]
#[allow(unsafe_code)]
#[path = "tests.rs"]
mod tests;
