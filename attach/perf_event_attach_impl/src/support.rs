// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Shared fixtures for the serial native perf and tail-call suites.
use crate::*;
use bpftime_kernel_user_map as _;
use bpftime_runtime::*;
pub(crate) use std::ffi::{CStr, CString};
pub(crate) use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
pub(crate) use std::ptr::{null, null_mut};
pub(crate) use std::{env, thread, time::Duration};

pub type Ptr = *mut u8;
pub use bpftime_runtime::Str as Name;
extern "C" {
    fn fork() -> i32;
    fn _exit(code: i32) -> !;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
}

pub fn preserves_errno<T>(run: impl FnOnce() -> T) -> T {
    let e = bpftime_runtime::errno_slot();
    e.set(33);
    let result = run();
    assert_eq!(e.get(), 33);
    result
}

// Owns a kernel BPF map created with four-byte keys and values.
pub struct KernelMap(OwnedFd, i32);
impl AsRawFd for KernelMap {
    fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

pub fn kernel_map(kind: i32, name: &CStr, n: u32, flags: u32) -> std::io::Result<KernelMap> {
    let mut raw = [0u8; 48];
    raw[0..4].copy_from_slice(&kind.to_ne_bytes());
    raw[4..8].copy_from_slice(&4u32.to_ne_bytes());
    raw[8..12].copy_from_slice(&4u32.to_ne_bytes());
    raw[12..16].copy_from_slice(&n.to_ne_bytes());
    raw[16..20].copy_from_slice(&flags.to_ne_bytes());
    let text = name.to_bytes();
    let len = text.len().min(15);
    raw[28..28 + len].copy_from_slice(&text[..len]);
    let mut attr = core::array::from_fn::<u64, 6, _>(|idx| {
        u64::from_ne_bytes(raw[idx * 8..(idx + 1) * 8].try_into().unwrap())
    });
    let fd =
        unsafe { bpftime_runtime::sys!(SYS_BPF, 0, attr.as_mut_ptr(), size_of_val(&attr)) } as i32;
    return_if!(fd < 0, Err(std::io::Error::from_raw_os_error(-fd)));
    Ok(KernelMap(unsafe { OwnedFd::from_raw_fd(fd) }, kind))
}

pub fn kernel_value(map: &KernelMap, key: u32) -> u32 {
    // Only single-value hash (1) and array (2) maps write exactly four bytes.
    assert!(matches!(map.1, 1 | 2));
    let mut value = 0u32;
    let mut attr = [
        u64::from(map.as_raw_fd() as u32),
        (&raw const key) as u64,
        (&raw mut value) as u64,
        0,
    ];
    let rc =
        unsafe { bpftime_runtime::sys!(SYS_BPF, 1, attr.as_mut_ptr(), size_of_val(&attr)) } as i32;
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
        unsafe { bpftime_destroy_global_shm() };
        unsafe { bpftime_rs_shm_remove(self.0.as_ptr()) };
    }
}

pub struct Collector(pub Sampler, bpftime_runtime::Addr);
// Only one thread polls. Workers execute already-loaded programs through the shared context.
unsafe impl Sync for Collector {}
impl Default for Collector {
    fn default() -> Self {
        let ctx = bpftime_attach_ctx_create();
        assert!(!ctx.is_null());
        assert_eq!(ctx_run(ctx, 2, -1), 0);
        Self(Sampler::empty(), ctx)
    }
}
impl Collector {
    pub fn poll(&self, only_async: bool) -> usize {
        self.0.poll_if(only_async, || true)
    }
    pub fn program(&self, fd: i32) -> *mut ProgState {
        let prog = bpftime_program(self.1, fd);
        assert!(!prog.is_null());
        prog
    }
    pub fn repeat(&self, fd: i32, count: usize, value: u64) {
        for mut ctx in core::iter::repeat_n(value, count) {
            self.run(fd, &mut ctx);
        }
    }
    pub fn run<T>(&self, fd: i32, ctx: &mut T) -> u64 {
        let (prog, mut value) = (self.program(fd), 0xdead);
        let data = std::ptr::from_mut(ctx).cast();
        let rc =
            unsafe { bpftime_rs_exec(prog, data, size_of::<T>(), &mut value, false, null_mut()) };
        assert_eq!(rc, 0);
        value
    }
}
impl Drop for Collector {
    fn drop(&mut self) {
        release_samples();
        close_context(self.1);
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
pub struct Child(pub(crate) i32);
impl Child {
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
        self.0 = if status & 255 == 127 { self.0 } else { 0 };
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
        return_if!(self.0 == 0);
        self.signal(9);
        assert_eq!(self.wait(0), 9);
    }
}
pub fn stop() {
    assert_eq!(unsafe { kill(std::process::id() as i32, 19) }, 0);
}
pub fn pause_ms(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}
pub fn with_sample(sample: Option<&PerfSample>, f: impl FnOnce()) {
    let tls = core::ptr::NonNull::new(helper_tls()).expect("helper tls");
    let slot = unsafe { &raw mut (*tls.as_ptr()).sample };
    let prev = unsafe { slot.replace(sample.map_or(null(), core::ptr::from_ref)) };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    unsafe { slot.write(prev) };
    res.unwrap_or_else(|e| std::panic::resume_unwind(e));
}
