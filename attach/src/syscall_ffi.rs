// SPDX-License-Identifier: MIT
// Linux and C++ ABI boundary. No Rust reference into a callback survives its invocation.
use super::syscall_table::{self, Probe, DEFAULT};
use super::syscall_trace::{Slots, EXEC_EVENT, EXIT_EVENT};
use super::{close, open, read, Addr, Override, Str};
use core::ffi::{c_char, CStr};
use core::mem::MaybeUninit;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering::*};

type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;
include!("ops.rs");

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
    static mut LINKS: MaybeUninit<[Link; 1024]> = MaybeUninit::uninit();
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
unsafe extern "C" fn bpftime_trace_event(_: Addr, s: *const c_char, out: *mut Addr) -> i32 {
    let text = CStr::from_ptr(s).to_bytes();
    let mut p = DEFAULT;
    let rc = bpftime_trace_parse(s, text.len(), Some(&mut p));
    let [a, b, c, d] = p.nr.to_ne_bytes();
    let word = usize::from_ne_bytes([a, b, c, d, p.enter as u8, p.event, p.abi, 0]);
    out.write(core::ptr::without_provenance_mut(word));
    rc
}
unsafe extern "C" fn bpftime_trace_arm(t: Addr, f: Run, p: Addr, e: Addr, k: i32) -> i32 {
    let mut link = (f, p);
    let bytes = e.addr().to_ne_bytes();
    // Read only the fields defined by bpftime_trace_event.
    let probe = bytes.as_ptr().cast::<Probe>().read_unaligned();
    bpftime_trace_attach(&*t.cast(), k, Some(&probe), (&raw mut link).cast())
}

extern "C" {
    fn __errno_location() -> *mut i32;
    fn syscall(nr: isize, ...) -> isize;
}

const O_CLOEXEC: i32 = 0x80000;
// On Linux ARM, 0x10000 is O_DIRECT.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: i32 = 0x4000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: i32 = 0x10000;

pub fn tracefs_available() -> bool {
    let path = c"/sys/kernel/tracing/events/syscalls";
    let fd = unsafe { open(path.as_ptr(), O_CLOEXEC | O_DIRECTORY) };
    if fd >= 0 {
        unsafe { close(fd) };
    }
    fd >= 0
}

pub fn read_id(path: &CStr, real: bool) -> Option<i32> {
    if !real {
        // lookup() always builds the canonical /sys/kernel/tracing path.
        let hash = path.to_bytes().iter().fold(2166136261u32, |h, &byte| {
            (h ^ u32::from(byte)).wrapping_mul(16777619)
        });
        return Some(1024 + (hash % 100_000_000) as i32);
    }
    let fd = unsafe { open(path.as_ptr(), O_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    let mut buf = [0; 16];
    let n = unsafe { read(fd, buf.as_mut_ptr().cast(), buf.len()) };
    unsafe { close(fd) };
    let id = core::str::from_utf8(buf.get(..n as usize)?)
        .ok()?
        .trim_ascii()
        .parse()
        .ok()?;
    (id >= 0).then_some(id)
}

#[no_mangle]
unsafe extern "C" fn bpftime_trace_parse(
    s: *const c_char,
    len: usize,
    out: Option<&mut Probe>,
) -> i32 {
    let bytes = if len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(s.cast(), len)
    };
    let text = core::str::from_utf8(bytes).unwrap_or("");
    let Some(out) = out else {
        return syscall_table::synthetic(text);
    };
    *out = DEFAULT;
    match syscall_table::parse(text) {
        Ok(probe) => {
            *out = probe;
            0
        }
        Err(e) => e,
    }
}

pub fn tid() -> i32 {
    unsafe { syscall(syscall_table::GETTID as isize) as i32 }
}

pub fn preserve_errno(run: impl FnOnce() -> i64) -> i64 {
    let slot = unsafe { __errno_location() };
    let saved = unsafe { *slot };
    let ret = run();
    unsafe { *slot = saved };
    ret
}

impl Trace {
    pub fn with_override(&self, run: impl FnOnce()) -> Option<i64> {
        extern "C" fn set(out: Addr, _: u64, value: u64) {
            unsafe { *out.cast::<Option<i64>>() = Some(value as i64) };
        }
        let mut value = None;
        unsafe {
            let slot = &raw mut (*super::bpftime_callback_state()).override_cb;
            let old = slot.replace(Override {
                set: Some(set),
                data: (&raw mut value).cast(),
            });
            run();
            slot.write(old);
        }
        value
    }

    pub fn run<T>(&self, index: usize, data: &mut T, len: usize) {
        unsafe { (self.run)(self.callbacks, index, core::ptr::from_mut(data).cast(), len) };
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
        .detach(id, |i| unsafe { (t.store)(t.callbacks, i, null_mut()) })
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
        Some(t) => bpftime_trace_dispatch(t, &call),
        None => invoke(ORIGINAL.load(Acquire), &call),
    }
}

#[no_mangle]
extern "C" fn _bpftime__setup_syscall_hooker_callback(hook: Option<&mut Hook>) {
    let Some(hook) = hook else { return };
    if !CURRENT.load(Acquire).is_null() {
        install_syscall_hook(hook);
    }
}

#[test]
fn linux_open_flags() {
    assert_eq!(O_CLOEXEC, 0x80000);
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    assert_eq!(O_DIRECTORY, 0x4000);
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    ))]
    assert_eq!(O_DIRECTORY, 0x10000);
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
