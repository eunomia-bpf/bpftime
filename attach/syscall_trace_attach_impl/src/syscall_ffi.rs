// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// Linux and C++ ABI boundary. No Rust reference into a callback survives its invocation.
pub use super::syscall_table::bpftime_trace_parse;
use super::syscall_table::{Probe, DEFAULT};
use super::syscall_trace::{Slots, CAPACITY, EXEC_EVENT, EXIT_EVENT};
use super::{Addr, Str};
use bpftime_attach_base::{enter, release};
pub use bpftime_attach_common::linux::Hook;
use bpftime_attach_common::linux::{self, OwnedFd};
use bpftime_attach_common::syscall_entry;
use bpftime_runtime::{bpftime_backend, bpftime_callback_state, return_if, Ops, Override, Run};
use core::sync::atomic::{AtomicPtr, Ordering::*};
use core::{cell::Cell, ffi::CStr, mem::MaybeUninit, ptr::null_mut};

// CLONE_VM | CLONE_SETTLS can return in a child with its own TLS.
// Look up the current thread's state separately for each phase and on drop.
pub(super) struct Dispatch;
impl Drop for Dispatch {
    fn drop(&mut self) {
        if let Some(state) = unsafe { bpftime_callback_state().as_mut() } {
            state.depth = 0;
        }
    }
}

#[repr(C)]
pub struct Trace {
    callbacks: Addr,
    orig: AtomicPtr<()>,
    store: unsafe extern "C" fn(Addr, usize, Addr),
    run: unsafe extern "C" fn(Addr, usize, Addr, usize),
    pub slots: Slots,
}

// The trampoline can outlive the instance. Clearing CURRENT on teardown
// leaves the last original syscall available for subsequent calls.
static CURRENT: AtomicPtr<Trace> = AtomicPtr::new(null_mut());
pub static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(null_mut());

unsafe fn bpftime_trace_set_global(trace: *mut Trace) {
    ORIGINAL.store(unsafe { (*trace).orig.load(Acquire) }, Release);
    CURRENT.store(trace, Release);
}

static mut INSTANCE: MaybeUninit<Trace> = MaybeUninit::uninit();
/// # Safety
/// Serialize initialization and teardown of the process-wide trace.
pub unsafe fn bpftime_trace_start() {
    let trace = (&raw mut INSTANCE).cast::<Trace>();
    unsafe { (*trace).orig.store(ORIGINAL.load(SeqCst), SeqCst) };
    unsafe { bpftime_trace_set_global(trace) };
    unsafe { (*trace).lifecycle(EXEC_EVENT) };
}

// A preload has one context. Its link pointers live until successful detach.
// The typed interface keeps its own Trace and callback storage.
/// # Safety
/// The context must be live and exclusively owned during registration.
pub unsafe fn bpftime_trace_register(ctx: Addr) -> i32 {
    type Link = (Run, Addr);
    unsafe extern "C" fn run(p: Addr, i: usize, mem: Addr, len: usize) {
        let (f, data) = unsafe { p.cast::<Link>().add(i).read() };
        unsafe { f(data, mem, len, &mut 0) };
    }
    unsafe extern "C" fn store(p: Addr, i: usize, src: Addr) {
        if !src.is_null() {
            unsafe { p.cast::<Link>().add(i).write(src.cast::<Link>().read()) };
        }
    }
    static mut LINKS: MaybeUninit<[Link; CAPACITY]> = MaybeUninit::uninit();
    let t = (&raw mut INSTANCE).cast::<Trace>();
    unsafe {
        t.write(Trace {
            callbacks: (&raw mut LINKS).cast(),
            orig: AtomicPtr::new(null_mut()),
            store,
            run,
            slots: core::mem::zeroed(),
        })
    };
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
    let free = unsafe { bpftime_backend(ctx, 8) }.is_null();
    unsafe { ops.register(ctx, if free { &[2, 8, 9] } else { &[2] }, t.cast()) }
}

// The private event is an opaque word, never dereferenced as a pointer.
unsafe extern "C" fn bpftime_trace_event(_: Addr, s: Str, out: *mut Addr) -> i32 {
    let mut p = DEFAULT;
    let rc = bpftime_trace_parse(
        unsafe { CStr::from_ptr(s) }.to_str().unwrap_or(""),
        Some(&mut p),
    );
    unsafe { out.write(core::ptr::without_provenance_mut(p.word())) };
    rc
}
unsafe extern "C" fn bpftime_trace_arm(t: Addr, f: Run, p: Addr, e: Addr, k: i32) -> i32 {
    let probe = Probe::from_word(e.addr());
    let mut link = (f, p);
    unsafe { bpftime_trace_attach(&*t.cast(), k, Some(&probe), (&raw mut link).cast()) }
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

impl Dispatch {
    pub fn with_override(&self, run: impl FnOnce()) -> Option<i64> {
        unsafe extern "C" fn set(out: Addr, _: u64, value: u64) {
            unsafe { out.cast::<Option<i64>>().write(Some(value as i64)) };
        }
        let mut value = None;
        let state = bpftime_callback_state();
        return_if!(state.is_null(), None);
        let slot = unsafe { &*(&raw mut (*state).override_cb).cast::<Cell<Override>>() };
        let old = slot.replace(Override {
            set: Some(set),
            data: (&raw mut value).cast(),
        });
        run();
        slot.set(old);
        value
    }
}
impl Trace {
    pub(super) fn begin(&self, active: bool) -> Option<Dispatch> {
        active.then(|| unsafe { enter() })??;
        Some(Dispatch)
    }
    pub fn run<T>(&self, index: usize, data: &mut [T]) {
        let len = size_of_val(data);
        unsafe { (self.run)(self.callbacks, index, data.as_mut_ptr().cast(), len) };
    }
}

/// # Safety
/// The link must match the trace store callback and outlive its registration.
pub unsafe fn bpftime_trace_attach(t: &Trace, kind: i32, data: Option<&Probe>, cb: Addr) -> i32 {
    t.slots
        .attach(kind, data, |i| unsafe { (t.store)(t.callbacks, i, cb) })
}

/// # Safety
/// The backend must reference the live trace that issued this link.
pub unsafe extern "C" fn bpftime_trace_detach(t: Addr, id: i32) -> i32 {
    let t = unsafe { &*t.cast::<Trace>() };
    t.slots
        .detach(id, |i| unsafe { (t.store)(t.callbacks, i, null_mut()) })
}

pub fn bpftime_trace_dispatch(t: &Trace, call: &[i64; 10]) -> i64 {
    let orig = t.orig.load(Acquire);
    t.dispatch(call, || unsafe { linux::invoke(orig, call) })
}

// The owner keeps the trace alive through dispatch and detach.
fn with_current<T>(run: impl FnOnce(&Trace) -> T) -> Option<T> {
    unsafe { CURRENT.load(Acquire).as_ref() }.map(run)
}

syscall_entry! {
    #[no_mangle]
    _bpftime__syscall_dispatcher(call) {
        with_current(|t| bpftime_trace_dispatch(t, &call))
            .unwrap_or_else(|| unsafe { linux::invoke(ORIGINAL.load(Acquire), &call) })
    }
}

#[no_mangle]
extern "C" fn _bpftime__setup_syscall_hooker_callback(hook: Option<&mut Hook>) {
    if let Some(hook) = hook.filter(|_| !CURRENT.load(Acquire).is_null()) {
        install_syscall_hook(hook);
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
    with_current(|t| t.orig.store(orig, Release));
    *hook = Some(_bpftime__syscall_dispatcher);
}

// Both entry points use the same signature and dispatch state.
core::arch::global_asm!(
    ".globl syscall_callback",
    ".set syscall_callback, _bpftime__syscall_dispatcher"
);

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
