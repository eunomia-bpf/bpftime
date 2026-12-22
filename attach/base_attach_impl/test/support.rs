// SPDX-License-Identifier: MIT
use bpftime_runtime_rs::{attach, handler, map, prog, shm};
use std::{
    env,
    ffi::{c_char, CStr},
    mem::zeroed,
    ptr::{null, null_mut},
    thread,
    time::Duration,
};

type Ptr = *mut u8;
type Name = *const c_char;
use bpftime_perf_event::*;
use bpftime_runtime_rs::{prog::PerfSample,handler::MapAttr};
use bpftime_kernel_user_map as _;

extern "C" {
    fn __errno_location() -> *mut i32;
    fn fork() -> i32;
    fn _exit(code: i32) -> !;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn bpf_map_create(kind: i32, name: Name, key: u32, val: u32, n: u32, opts: Ptr) -> i32;
}

struct Session(String);
impl Session {
    fn new(rules: &str) -> Self {
        let name = format!("attach-{}", std::process::id());
        env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
        env::set_var("BPFTIME_ASYNC_EXEC", rules);
        env::set_var("BPFTIME_ASYNC_EXEC_QUEUE_SIZE", "16");
        env::set_var("BPFTIME_ASYNC_EXEC_STACK_SIZE", "4096");
        unsafe {
            assert_eq!(shm::initialize(0), Ok(()));
        }
        Self(name)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            shm::detach();
            shm::unlink(self.0.as_bytes());
        }
    }
}

struct Collector {
    sampler: *mut Sampler,
    ctx: *mut std::ffi::c_void,
}
// Only one thread polls. Workers execute already-loaded programs through the shared context.
unsafe impl Sync for Collector {}
impl Collector {
    fn new() -> Self {
        unsafe {
            let ctx = attach::create();
            let sampler = bpftime_perf_event_new();
            assert!(!ctx.is_null() && !sampler.is_null());
            assert_eq!(attach::run(ctx, 2, -1), 0);
            Self { sampler, ctx }
        }
    }
    fn poll(&self, only_async: bool) -> usize {
        unsafe { bpftime_perf_event_poll(self.sampler, self.ctx.cast(), only_async) }
    }
    fn run<T>(&self, fd: i32, ctx: &mut T) -> u64 {
        unsafe {
            let prog = attach::program_ptr(self.ctx, fd);
            assert!(!prog.is_null());
            let mut value = 0xdead;
            let data = std::ptr::from_mut(ctx).cast();
            let rc = prog::exec(prog, data, size_of::<T>(), &mut value, false, null_mut());
            assert_eq!(rc, 0);
            value
        }
    }
}
impl Drop for Collector {
    fn drop(&mut self) {
        unsafe {
            bpftime_perf_event_drop(self.sampler);
            attach::destroy(self.ctx);
        }
    }
}

fn map(kind: i32, n: u32) -> i32 {
    map_with_id(kind, n, 0)
}
fn map_with_id(kind: i32, n: u32, id: u32) -> i32 {
    let attr = MapAttr {
        ty: kind,
        kernel_bpf_map_id: id,
        key_size: 4,
        value_size: if matches!(kind, 3 | 4 | 1004) { 4 } else { 8 },
        max_ents: n,
        ..unsafe { zeroed() }
    };
    let fd = unsafe { map::create(-1, c"test".as_ptr(), attr) };
    assert!(fd >= 0, "map {kind}: {fd}");
    fd
}
fn put(fd: i32, key: i32, value: i32) {
    assert_eq!(unsafe { map::update(fd, (&raw const key).cast(), (&raw const value).cast(), 0, true) }, 0);
}
fn get(fd: i32, key: i32) -> u64 {
    unsafe {
        let value = map::lookup(fd, (&raw const key).cast(), true).cast::<u64>();
        *value.as_ref().unwrap()
    }
}
fn prog(name: &CStr, kind: i32, code: &[u64]) -> i32 {
    let fd = unsafe { handler::create_program(-1, code.as_ptr().cast(), code.len(), name.as_ptr(), kind) };
    assert!(fd >= 0, "{name:?}: {fd}");
    fd
}

// One instruction per word, with the low register nibble naming the destination.
const fn ins(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    op as u64
        | (dst as u64) << 8
        | (src as u64) << 12
        | (off as u16 as u64) << 16
        | (imm as u64) << 32
}
const EXIT: u64 = 0x95;
const fn mov(dst: u8, v: i32) -> u64 {
    ins(0xb7, dst, 0, 0, v)
}
const fn copy(dst: u8, src: u8) -> u64 {
    ins(0xbf, dst, src, 0, 0)
}
const fn add(dst: u8, v: i32) -> u64 {
    ins(7, dst, 0, 0, v)
}
const fn call(id: i32) -> u64 {
    ins(0x85, 0, 0, 0, id)
}
fn lookup(fd: i32, key: i32) -> [u64; 6] {
    [
        ins(0x62, 10, 0, -4, key),
        ins(0x18, 1, 1, 0, fd),
        0,
        copy(2, 10),
        add(2, -4),
        call(1),
    ]
}
fn increment(code: &mut Vec<u64>, fd: i32, key: i32) {
    code.extend(lookup(fd, key));
    code.extend([
        ins(0x15, 0, 0, 3, 0),
        ins(0x79, 3, 0, 0, 0),
        add(3, 1),
        ins(0x7b, 0, 3, 0, 0),
    ]);
}
fn store(code: &mut Vec<u64>, fd: i32, key: i32, reg: u8) {
    code.extend(lookup(fd, key));
    code.extend([ins(0x15, 0, 0, 1, 0), ins(0x7b, 0, reg, 0, 0)]);
}

// Stopping in the child lets the parent observe a precise point in a write.
struct Child(i32);
impl Child {
    fn start(f: impl FnOnce()) -> Self {
        unsafe {
            let pid = fork();
            assert!(pid >= 0);
            if pid == 0 {
                let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
                _exit(i32::from(!ok));
            }
            Self(pid)
        }
    }
    fn stopped(f: impl FnOnce()) -> Self {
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
    fn finish(mut self) {
        assert_eq!(self.wait(0), 0);
    }
    fn signal(&self, sig: i32) {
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
fn stop() {
    assert_eq!(unsafe { kill(std::process::id() as i32, 19) }, 0);
}
fn pause_ms(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}
