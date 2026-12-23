// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Shared fixtures for the serial native perf and tail-call suites.
extern crate std;
use crate::*;
use bpftime_kernel_user_map as _;
use bpftime_runtime::*;
use std::{
    env,
    ffi::{CStr, CString},
    format,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    ptr::{null, null_mut},
    thread,
    time::Duration,
    vec::Vec,
};

pub type Ptr = *mut u8;
pub use bpftime_attach_common::Str as Name;
extern "C" {
    pub fn __errno_location() -> *mut i32;
    fn fork() -> i32;
    fn _exit(code: i32) -> !;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn bpf_map_create(kind: i32, name: Name, key: u32, val: u32, n: u32, opts: *const u64) -> i32;
    fn bpf_map_lookup_elem(fd: i32, key: &u32, value: &mut u32) -> i32;
}

pub fn preserves_errno<T>(run: impl FnOnce() -> T) -> T {
    unsafe { *__errno_location() = 33 };
    let result = run();
    assert_eq!(unsafe { *__errno_location() }, 33);
    result
}

// These fixtures use four-byte kernel keys and values.
pub fn kernel_map(kind: i32, name: &CStr, n: u32, flags: u32) -> std::io::Result<OwnedFd> {
    // The extensible options prefix ends with map_flags at offset 28.
    let opts = [32u64, 0, 0, u64::from(flags) << 32];
    let ptr = if flags == 0 { null() } else { opts.as_ptr() };
    let fd = unsafe { bpf_map_create(kind, name.as_ptr(), 4, 4, n, ptr) };
    (fd >= 0)
        .then(|| unsafe { OwnedFd::from_raw_fd(fd) })
        .ok_or_else(std::io::Error::last_os_error)
}

/// # Safety
/// The descriptor must refer to a map with four-byte keys and values.
pub unsafe fn kernel_value(map: &OwnedFd, key: u32) -> u32 {
    let mut value = 0;
    let rc = unsafe { bpf_map_lookup_elem(map.as_raw_fd(), &key, &mut value) };
    assert_eq!(rc, 0);
    value
}

pub struct Session(pub CString);
impl Session {
    pub fn ring(&self) -> &AsyncRing {
        unsafe { bpftime_async_ring().as_ref().unwrap() }
    }
    pub fn new(rules: &str) -> Self {
        let name = format!("attach-{}", std::process::id());
        env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
        env::set_var("BPFTIME_ASYNC_EXEC", rules);
        env::set_var("BPFTIME_ASYNC_EXEC_QUEUE_SIZE", "16");
        env::set_var("BPFTIME_ASYNC_EXEC_STACK_SIZE", "4096");
        unsafe { bpftime_initialize_global_shm(0) };
        Self(CString::new(name).unwrap())
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            bpftime_destroy_global_shm();
            bpftime_rs_shm_remove(self.0.as_ptr());
        }
    }
}

pub struct Collector {
    sampler: *mut Sampler,
    ctx: bpftime_attach_common::Addr,
}
// Only one thread polls. Workers execute already-loaded programs through the shared context.
unsafe impl Sync for Collector {}
impl Default for Collector {
    fn default() -> Self {
        let ctx = bpftime_attach_ctx_create();
        let sampler = bpftime_perf_event_new();
        let collector = Self { sampler, ctx };
        assert!(!ctx.is_null() && !sampler.is_null());
        assert_eq!(unsafe { bpftime_ctx_run(ctx, 2, -1) }, 0);
        collector
    }
}
impl Collector {
    pub fn sampler(&self) -> &Sampler {
        unsafe { &*self.sampler }
    }
    pub fn poll(&self, only_async: bool) -> usize {
        unsafe { bpftime_perf_event_poll(self.sampler, self.ctx.cast(), only_async) }
    }
    pub fn program(&self, fd: i32) -> *mut ProgState {
        let prog = unsafe { bpftime_program(self.ctx, fd) };
        assert!(!prog.is_null());
        prog
    }
    pub fn repeat(&self, fd: i32, count: usize, value: u64) {
        for mut ctx in core::iter::repeat_n(value, count) {
            self.run(fd, &mut ctx);
        }
    }
    pub fn run<T>(&self, fd: i32, ctx: &mut T) -> u64 {
        let prog = self.program(fd);
        let mut value = 0xdead;
        let data = std::ptr::from_mut(ctx).cast();
        let rc =
            unsafe { bpftime_rs_exec(prog, data, size_of::<T>(), &mut value, false, null_mut()) };
        assert_eq!(rc, 0);
        value
    }
}
impl Drop for Collector {
    fn drop(&mut self) {
        unsafe {
            bpftime_perf_event_drop(self.sampler);
            bpftime_ctx_destroy(self.ctx);
        }
    }
}

pub fn map(kind: i32, n: u32) -> i32 {
    map_with_id(kind, n, 0)
}
pub fn map_with_id(kind: i32, n: u32, id: u32) -> i32 {
    let small = matches!(kind, 3 | 4 | 1002 | 1004);
    let attr = MapAttr {
        ty: kind,
        kernel_bpf_map_id: id,
        key_size: 4,
        value_size: if small { 4 } else { 8 },
        max_ents: n,
        ..Default::default()
    };
    let name = if kind == 1002 { c"stride" } else { c"test" };
    let fd = unsafe { bpftime_maps_create(-1, name.as_ptr(), attr) };
    assert!(fd >= 0, "map {kind}: {fd}");
    fd
}
pub fn put(fd: i32, key: i32, value: i32) {
    let (k, v) = ((&raw const key).cast(), (&raw const value).cast());
    assert_eq!(unsafe { bpftime_map_update_elem(fd, k, v, 0) }, 0);
}
pub fn element(fd: i32, key: i32) -> *const u8 {
    unsafe { bpftime_map_lookup_elem(fd, (&raw const key).cast()) }
}
pub fn get(fd: i32, key: i32) -> u64 {
    unsafe { *element(fd, key).cast::<u64>().as_ref().unwrap() }
}
pub fn delete(fd: i32, key: i32) {
    let rc = unsafe { bpftime_map_delete_elem_with_origin(fd, (&raw const key).cast(), true) };
    assert_eq!(rc, 0);
}
pub fn returning_zero(name: &CStr, kind: i32, mut code: Vec<u64>) -> i32 {
    code.extend([mov(0, 0), EXIT]);
    prog(name, kind, &code)
}
pub fn prog(name: &CStr, kind: i32, code: &[u64]) -> i32 {
    prog_at(-1, name, kind, code)
}
pub fn prog_at(slot: i32, name: &CStr, kind: i32, code: &[u64]) -> i32 {
    let ptr = code.as_ptr().cast();
    let fd = unsafe { bpftime_progs_create(slot, ptr, code.len(), name.as_ptr(), kind) };
    assert!(fd >= 0, "{name:?}: {fd}");
    fd
}

// One instruction per word, with the low register nibble naming the destination.
pub const fn ins(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let regs = op as u64 | (dst as u64) << 8 | (src as u64) << 12;
    regs | (off as u16 as u64) << 16 | (imm as u64) << 32
}
pub const EXIT: u64 = 0x95;
pub const fn mov(dst: u8, v: i32) -> u64 {
    ins(0xb7, dst, 0, 0, v)
}
pub const fn copy(dst: u8, src: u8) -> u64 {
    ins(0xbf, dst, src, 0, 0)
}
pub const fn add(dst: u8, v: i32) -> u64 {
    ins(7, dst, 0, 0, v)
}
pub const fn call(id: i32) -> u64 {
    ins(0x85, 0, 0, 0, id)
}
pub fn lookup(fd: i32, key: i32) -> [u64; 6] {
    let key = ins(0x62, 10, 0, -4, key);
    let map = ins(0x18, 1, 1, 0, fd);
    [key, map, 0, copy(2, 10), add(2, -4), call(1)]
}
pub fn increment(code: &mut Vec<u64>, fd: i32, key: i32) {
    code.extend(lookup(fd, key));
    code.extend([ins(0x15, 0, 0, 3, 0), ins(0x79, 3, 0, 0, 0)]);
    code.extend([add(3, 1), ins(0x7b, 0, 3, 0, 0)]);
}
pub fn store(code: &mut Vec<u64>, fd: i32, key: i32, reg: u8) {
    code.extend(lookup(fd, key));
    code.extend([ins(0x15, 0, 0, 1, 0), ins(0x7b, 0, reg, 0, 0)]);
}

pub fn with_workers(n: usize, run: impl Fn(usize) + Sync, main: impl FnOnce()) {
    thread::scope(|scope| {
        let run = &run;
        for i in 0..n {
            scope.spawn(move || run(i));
        }
        main();
    });
}

// Stopping in the child lets the parent observe a precise point in a write.
pub struct Child(i32);
impl Child {
    pub fn pid(&self) -> i32 {
        self.0
    }
    pub fn start(f: impl FnOnce()) -> Self {
        let pid = unsafe { fork() };
        assert!(pid >= 0);
        if pid == 0 {
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
            unsafe { _exit(i32::from(!ok)) };
        }
        Self(pid)
    }
    pub fn stopped(f: impl FnOnce()) -> Self {
        let mut child = Self::start(f);
        assert_eq!(child.wait(2), 19 << 8 | 127);
        child
    }
    fn wait(&mut self, flags: i32) -> i32 {
        let mut status = 0;
        assert_eq!(unsafe { waitpid(self.0, &mut status, flags) }, self.0);
        if status & 255 != 127 {
            self.0 = 0;
        }
        status
    }
    pub fn finish(mut self) {
        assert_eq!(self.wait(0), 0);
    }
    pub fn signal(&self, sig: i32) {
        assert_eq!(unsafe { kill(self.0, sig) }, 0);
    }
}
impl Drop for Child {
    fn drop(&mut self) {
        if self.0 > 0 {
            self.signal(9);
            assert_eq!(self.wait(0), 9);
        }
    }
}
pub fn stop() {
    assert_eq!(unsafe { kill(std::process::id() as i32, 19) }, 0);
}
pub fn pause_ms(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}
