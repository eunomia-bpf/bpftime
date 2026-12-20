// SPDX-License-Identifier: MIT
// Linux and C++ ABI boundary. No Rust reference into a callback survives its invocation.
use super::syscall_table::{self, Probe, DEFAULT};
use super::syscall_trace::{Slots, EXEC_EVENT, EXIT_EVENT};
use super::{close, open, read, Addr, Str};
use core::ffi::{c_char, CStr};
use core::ptr::null_mut;

type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;
#[repr(C)]
pub struct Trace<'a> {
    pub slots: &'a Slots,
    callbacks: Addr,
}

extern "C" {
    fn bpftime_trace_current(cb: &mut Addr, orig: &mut Hook) -> *const Slots;
    fn bpftime_trace_publish(orig: Hook) -> bool;
    fn bpftime_trace_store(callbacks: Addr, index: usize, src: Addr);
    fn bpftime_trace_run(callbacks: Addr, index: usize, data: Addr, len: usize);
    fn bpftime_trace_enter() -> bool;
    fn bpftime_trace_leave();
    fn bpftime_trace_override(f: Option<extern "C" fn(Addr, u64, u64)>, ctx: Addr);
    fn bpftime_trace_hash(path: Str) -> i32;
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
        return Some(unsafe { bpftime_trace_hash(path.as_ptr()) });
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

pub fn enter() -> bool {
    unsafe { bpftime_trace_enter() }
}
pub fn leave() {
    unsafe { bpftime_trace_leave() }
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

pub fn with_override(run: impl FnOnce()) -> Option<i64> {
    extern "C" fn set(out: Addr, _: u64, value: u64) {
        unsafe { *out.cast::<Option<i64>>() = Some(value as i64) };
    }
    let mut value = None;
    unsafe { bpftime_trace_override(Some(set), core::ptr::from_mut(&mut value).cast()) };
    run();
    unsafe { bpftime_trace_override(None, null_mut()) };
    value
}

impl Trace<'_> {
    pub fn run<T>(&self, index: usize, data: &mut T, len: usize) {
        unsafe { bpftime_trace_run(self.callbacks, index, core::ptr::from_mut(data).cast(), len) };
    }
}

#[no_mangle]
extern "C" fn bpftime_trace_attach(t: Trace, kind: i32, data: Option<&Probe>, cb: Addr) -> i32 {
    t.slots.attach(kind, data, |i| unsafe {
        bpftime_trace_store(t.callbacks, i, cb)
    })
}

#[no_mangle]
extern "C" fn bpftime_trace_detach(t: Trace, id: i32) -> i32 {
    t.slots.detach(id, |i| unsafe {
        bpftime_trace_store(t.callbacks, i, null_mut())
    })
}

#[no_mangle]
extern "C" fn bpftime_trace_process(t: Trace, exec: bool) {
    t.lifecycle(if exec { EXEC_EVENT } else { EXIT_EVENT });
}

#[no_mangle]
extern "C" fn bpftime_trace_dispatch(t: Trace, orig: Hook, call: &[i64; 10]) -> i64 {
    t.dispatch(call, || invoke(orig, call))
}

fn invoke(orig: Hook, call: &[i64; 10]) -> i64 {
    let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
    orig.map_or(-38, |fptr| fptr(nr, a, b, c, d, e, f, ip, sp, bp))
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
    let (mut callbacks, mut orig) = (null_mut(), None);
    match unsafe { bpftime_trace_current(&mut callbacks, &mut orig).as_ref() } {
        Some(slots) => bpftime_trace_dispatch(Trace { slots, callbacks }, orig, &call),
        None => invoke(orig, &call),
    }
}

#[no_mangle]
extern "C" fn _bpftime__setup_syscall_hooker_callback(hook: Option<&mut Hook>) {
    let Some(hook) = hook else { return };
    if unsafe { bpftime_trace_publish(*hook) } {
        *hook = Some(_bpftime__syscall_dispatcher);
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
