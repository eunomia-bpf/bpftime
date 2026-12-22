// SPDX-License-Identifier: MIT
// Linux and C++ ABI boundary. No Rust reference into a callback survives its invocation.
use super::syscall_table::{self, Probe, DEFAULT};
use super::syscall_trace::{Slots, CAPACITY, EXEC_EVENT, EXIT_EVENT};
use super::{Addr, Override, Str};
use bpftime_attach_common::linux;
use core::cell::Cell;
use core::ffi::CStr;
use core::mem::MaybeUninit;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering::*};

type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;
include!("../../common/ops.rs");

pub fn begin() -> bool {
    unsafe { super::enter().is_some() }
}
pub fn leave() {
    unsafe { (*super::bpftime_callback_state()).depth = 0 }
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
#[export_name = "global_syscall_trace_attach_impl"]
static CURRENT: AtomicPtr<Trace> = AtomicPtr::new(null_mut());
#[export_name = "global_orig_syscall"]
static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(null_mut());

#[no_mangle]
unsafe extern "C" fn bpftime_trace_set_global(trace: *mut Trace) {
    ORIGINAL.store((*trace).orig.load(Acquire), Release);
    CURRENT.store(trace, Release);
}

static mut INSTANCE: MaybeUninit<Trace> = MaybeUninit::uninit();
#[no_mangle]
unsafe extern "C" fn bpftime_trace_start() {
    let trace = (&raw mut INSTANCE).cast::<Trace>();
    (*trace).orig.store(ORIGINAL.load(SeqCst), SeqCst);
    bpftime_trace_set_global(trace);
    bpftime_trace_process(&*trace, true);
}

// A preload has one context. Its link pointers live until successful detach.
// The typed interface keeps its own Trace and callback storage.
#[no_mangle]
unsafe extern "C" fn bpftime_trace_register(ctx: Addr) -> i32 {
    extern "C" {
        fn bpftime_backend(ctx: Addr, ty: i32) -> Addr;
    }
    type Link = (Run, Addr);
    unsafe extern "C" fn run(p: Addr, i: usize, mem: Addr, len: usize) {
        let (f, data) = p.cast::<Link>().add(i).read();
        f(data, mem, len, &mut 0);
    }
    unsafe extern "C" fn store(p: Addr, i: usize, src: Addr) {
        if !src.is_null() {
            p.cast::<Link>().add(i).write(src.cast::<Link>().read());
        }
    }
    static mut LINKS: MaybeUninit<[Link; CAPACITY]> = MaybeUninit::uninit();
    let t = (&raw mut INSTANCE).cast::<Trace>();
    t.write(Trace {
        callbacks: (&raw mut LINKS).cast(),
        orig: AtomicPtr::new(null_mut()),
        store,
        run,
        slots: core::mem::zeroed(),
    });
    let ops = Ops {
        attach: bpftime_trace_arm,
        detach: bpftime_trace_detach,
        parse: bpftime_trace_event,
        free: release,
        mapped: None,
        destroy: release,
        signal: false,
        helpers: None,
        stack: None,
    };
    // A linked device factory can already own kprobe and kretprobe.
    let free = bpftime_backend(ctx, 8).is_null();
    let ids: &[i32] = if free { &[2, 8, 9] } else { &[2] };
    ops.register(ctx, ids, t.cast())
}

// The private event is an opaque word, never dereferenced as a pointer.
unsafe extern "C" fn bpftime_trace_event(_: Addr, s: Str, out: *mut Addr) -> i32 {
    let mut p = DEFAULT;
    let rc = bpftime_trace_parse(s, CStr::from_ptr(s).count_bytes(), Some(&mut p));
    let [a, b, c, d] = p.nr.to_ne_bytes();
    let word = usize::from_ne_bytes([a, b, c, d, p.enter as u8, p.event, p.abi, 0]);
    out.write(core::ptr::without_provenance_mut(word));
    rc
}
unsafe extern "C" fn bpftime_trace_arm(t: Addr, f: Run, p: Addr, e: Addr, k: i32) -> i32 {
    let [a, b, c, d, enter, event, abi, _] = e.addr().to_ne_bytes();
    let probe = Probe {
        nr: i32::from_ne_bytes([a, b, c, d]),
        enter: enter != 0,
        event,
        abi,
    };
    let mut link = (f, p);
    bpftime_trace_attach(&*t.cast(), k, Some(&probe), (&raw mut link).cast())
}

extern "C" {
    fn __errno_location() -> *mut Cell<i32>;
    fn syscall(nr: isize, ...) -> isize;
}

// On Linux ARM, 0x10000 is O_DIRECT.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: i32 = 0x4000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: i32 = 0x10000;

pub fn tracefs_available() -> bool {
    let path = c"/sys/kernel/tracing/events/syscalls";
    linux::with_file(path, O_DIRECTORY, |_| ()).is_some()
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
    let n = linux::with_file(path, 0, |fd| linux::read(fd, &mut buf))?;
    let text = core::str::from_utf8(buf.get(..n)?).ok()?;
    let id = text.trim_ascii().parse().ok()?;
    (id >= 0).then_some(id)
}

#[no_mangle]
unsafe extern "C" fn bpftime_trace_parse(s: Str, len: usize, out: Option<&mut Probe>) -> i32 {
    let bytes = if len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(s.cast(), len)
    };
    let text = core::str::from_utf8(bytes).unwrap_or("");
    let Some(out) = out else {
        return syscall_table::synthetic(text);
    };
    let probe = syscall_table::parse(text);
    *out = probe.unwrap_or(DEFAULT);
    probe.err().unwrap_or(0)
}

pub fn tid() -> i32 {
    unsafe { syscall(syscall_table::GETTID as isize) as i32 }
}

pub fn preserve_errno(run: impl FnOnce() -> i64) -> i64 {
    let slot = unsafe { &*__errno_location() };
    let saved = slot.get();
    let ret = run();
    slot.set(saved);
    ret
}

impl Trace {
    pub fn with_override(&self, run: impl FnOnce()) -> Option<i64> {
        unsafe extern "C" fn set(out: Addr, _: u64, value: u64) {
            out.cast::<Option<i64>>().write(Some(value as i64));
        }
        let mut value = None;
        let slot = unsafe {
            let state = super::bpftime_callback_state();
            let ptr = &raw mut (*state).override_cb;
            &*ptr.cast::<Cell<Override>>()
        };
        let old = slot.replace(Override {
            set: Some(set),
            data: (&raw mut value).cast(),
        });
        run();
        slot.set(old);
        value
    }

    pub fn run<T>(&self, index: usize, data: &mut [T]) {
        let len = size_of_val(data);
        unsafe { (self.run)(self.callbacks, index, data.as_mut_ptr().cast(), len) };
    }
}

#[no_mangle]
extern "C" fn bpftime_trace_attach(t: &Trace, kind: i32, data: Option<&Probe>, cb: Addr) -> i32 {
    t.slots
        .attach(kind, data, |i| unsafe { (t.store)(t.callbacks, i, cb) })
}

#[no_mangle]
unsafe extern "C" fn bpftime_trace_detach(t: Addr, id: i32) -> i32 {
    let t = &*t.cast::<Trace>();
    t.slots
        .detach(id, |i| (t.store)(t.callbacks, i, null_mut()))
}

#[no_mangle]
extern "C" fn bpftime_trace_process(t: &Trace, exec: bool) {
    t.lifecycle(if exec { EXEC_EVENT } else { EXIT_EVENT });
}

#[no_mangle]
extern "C" fn bpftime_trace_dispatch(t: &Trace, call: &[i64; 10]) -> i64 {
    let orig = t.orig.load(Acquire);
    t.dispatch(call, || invoke(orig, call))
}

fn invoke(orig: *mut (), call: &[i64; 10]) -> i64 {
    let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
    // Linux function pointers fit in one pointer word. Only Hook values
    // from the owner or the setup entry point are stored here.
    let hook = unsafe { core::mem::transmute::<*mut (), Hook>(orig) };
    hook.map_or(-38, |fptr| fptr(nr, a, b, c, d, e, f, ip, sp, bp))
}

#[no_mangle]
extern "C" fn _bpftime__syscall_dispatcher(
    nr: i64,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    e: i64,
    f: i64,
    ip: i64,
    sp: i64,
    bp: i64,
) -> i64 {
    let call = [nr, a, b, c, d, e, f, ip, sp, bp];
    match unsafe { CURRENT.load(Acquire).as_ref() } {
        Some(t) => {
            let orig = t.orig.load(Acquire);
            t.dispatch(&call, || invoke(orig, &call))
        }
        None => invoke(ORIGINAL.load(Acquire), &call),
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

#[no_mangle]
extern "C" fn bpftime_trace_end() {
    if let Some(t) = unsafe { CURRENT.swap(null_mut(), AcqRel).as_ref() } {
        bpftime_trace_process(t, false);
    }
}

// The preload hook may be installed before a session publishes its trace.
#[no_mangle]
extern "C" fn install_syscall_hook(hook: &mut Hook) {
    let orig = hook.map_or(null_mut(), |f| f as *mut ());
    ORIGINAL.store(orig, Release);
    if let Some(t) = unsafe { CURRENT.load(Acquire).as_ref() } {
        t.orig.store(orig, Release);
    }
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
