// SPDX-License-Identifier: MIT
mod os;
mod sample;
mod tls;
use crate::raw;
use core::{
    cell::UnsafeCell,
    ffi::{c_char, CStr},
    ptr::{null, null_mut},
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*},
};
use os::*;
use sample::*;
use tls::Tls;

const SECOND: u64 = 1_000_000_000;
type Ptr = *mut u8;
type Name = *const c_char;
// LP64 mutex plus state word, as in the runtime's generated header.
type ShmLock =
    UnsafeCell<[u64; 6 + cfg!(all(target_arch = "aarch64", target_env = "gnu")) as usize]>;
include!(concat!(env!("OUT_DIR"), "/abi.rs"));
extern "C" {
    fn bpftime_rs_clock(id: i32) -> u64;
    fn bpftime_next_live(fd: i32) -> i32;
    fn bpftime_handler(fd: i32, kind: i32) -> *const Handler;
    fn bpftime_perf_data(fd: i32) -> *const PerfData;
    fn bpftime_pid_slots(server: bool) -> *const core::sync::atomic::AtomicI32;
    fn bpftime_ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32;
    fn bpftime_program(ctx: Ptr, fd: i32) -> Ptr;
    fn bpftime_tls_state() -> *mut HelperTls;
    fn bpftime_rs_exec(p: Ptr, d: Ptr, n: usize, out: &mut u64, signal: bool, link: Ptr) -> i32;
    fn bpftime_async_ring() -> *mut AsyncRing;
    fn bpftime_async_slot(i: i32) -> *mut AsyncSlot;
    fn bpftime_async_stack(i: i32) -> Ptr;
    fn bpftime_shm_lock_try_acquire(lock: *const ShmLock) -> bool;
    fn bpftime_shm_lock_release(lock: *const ShmLock);
    fn bpftime_vcpu_override_enter(cpu: i32, prev: &mut i32, leased: &mut bool);
    fn bpftime_vcpu_override_leave(cpu: i32, leased: bool);
    fn getpagesize() -> i32;
    fn getenv(name: *const c_char) -> *const c_char;
}
unsafe fn env(name: &CStr, default: u64) -> u64 {
    let p = getenv(name.as_ptr());
    if p.is_null() {
        return default;
    }
    let n = number(CStr::from_ptr(p).to_bytes(), 10);
    n.filter(|v| *v != 0).unwrap_or(default)
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_stack() -> u32 {
    env(c"BPFTIME_PERF_STACK_BYTES", 8192).clamp(1024, 65528) as u32 & !7
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_pages(stack: u32, page: usize) -> usize {
    let ps = if page == 0 { 4096 } else { page };
    let n = env(c"BPFTIME_PERF_RING_PAGES", 65536usize.div_ceil(ps) as u64);
    (n as usize)
        .max(((stack as usize + 4096) * 2).div_ceil(ps))
        .min(1024)
        .next_power_of_two()
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_ticks(p: *const c_char, out: &mut u64) -> bool {
    let n = (!p.is_null()).then(|| CStr::from_ptr(p).to_bytes());
    n.and_then(ticks).map(|v| *out = v).is_some()
}
unsafe fn program(ctx: Ptr, fd: i32) -> Ptr {
    let p = bpftime_program(ctx, fd);
    if !p.is_null() {
        return p;
    }
    bpftime_ctx_run(ctx, 2, -1);
    bpftime_program(ctx, fd)
}
fn comm_ptr(name: &[c_char; 16]) -> *const c_char {
    let p = name.as_ptr();
    if name[0] == 0 {
        null()
    } else {
        p
    }
}
unsafe fn exec(p: Ptr, sample: &PerfSample, data: Ptr, len: usize) {
    let tls = bpftime_tls_state();
    if tls.is_null() {
        return;
    }
    let slot = &raw mut (*tls).sample;
    let old = slot.replace(sample);
    bpftime_rs_exec(p, data, len, &mut 0, false, null_mut());
    slot.write(old);
}
unsafe fn drain_async(ctx: Ptr, cursor: &mut u32) -> usize {
    let Some(ring) = bpftime_async_ring().as_ref() else {
        return 0;
    };
    let tls = bpftime_tls_state();
    if tls.is_null() {
        return 0;
    }
    let mut drained = 0;
    for _ in 0..ring.capacity {
        let i = (*cursor & ring.mask) as i32;
        *cursor = cursor.wrapping_add(1);
        let Some(slot) = bpftime_async_slot(i).as_ref() else {
            continue;
        };
        let s = &slot.frame;
        if s.ready.load(Acquire) == 0 || !bpftime_shm_lock_try_acquire(&slot.lock) {
            continue;
        }
        if s.ready.load(Acquire) != 0 {
            if s.executing.load(Relaxed) != 0 {
                ring.dead_skipped.fetch_add(1, Relaxed);
            } else {
                s.executing.store(1, Relaxed);
                let p = program(ctx, s.target_prog_fd);
                let n = s.ctx_len as usize;
                if !p.is_null() && n > 0 && n <= s.ctx_buf.len() {
                    let mut data = s.ctx_buf;
                    let depth = &raw mut (*tls).depth;
                    let prev = depth.replace(s.tail_call_depth.into());
                    let vcpu = ring.real_ncpu as i32 + i;
                    let cpu = if s.tail_call_depth > 0 { vcpu } else { -1 };
                    let (mut old, mut leased) = (0, false);
                    bpftime_vcpu_override_enter(cpu, &mut old, &mut leased);
                    let stack = if s.stack_len == 0 {
                        null()
                    } else {
                        bpftime_async_stack(i)
                    };
                    let sample = PerfSample {
                        pid: s.pid,
                        tid: s.tid,
                        fsbase: s.fsbase,
                        stack_rsp: s.stack_rsp,
                        stack_data: stack,
                        stack_len: s.stack_len as usize,
                        comm: comm_ptr(&s.comm),
                        ktime_ns: s.ktime_ns,
                        has_cookie: s.has_cookie != 0,
                        attach_cookie: s.attach_cookie,
                        func_ip: s.func_ip,
                    };
                    exec(p, &sample, data.as_mut_ptr(), n);
                    depth.write(prev);
                    bpftime_vcpu_override_leave(old, leased);
                }
                drained += 1;
                ring.consumed.fetch_add(1, Relaxed);
            }
            s.executing.store(0, Relaxed);
            s.ready.store(0, Release);
        }
        bpftime_shm_lock_release(&slot.lock);
    }
    drained
}
#[derive(Clone, Copy)]
struct Spec {
    prog: i32,
    config: i64,
    target: i32,
    rate: u64,
    freq: bool,
}
#[derive(Clone, Copy)]
struct Task {
    spec: Spec,
    pid: i32,
    tid: i32,
    delta: u64,
    due: u64,
}
impl Task {
    fn key(&self) -> (i32, i64, i32) {
        (self.spec.prog, self.spec.config, self.tid)
    }
}
#[derive(Clone, Copy, Default)]
struct Activity {
    tid: i32,
    ticks: u64,
    delta: u64,
    gen: u64,
    idle: u32,
}

struct State {
    specs: Table<Spec>,
    processes: Table<i32>,
    tasks: Table<Task>,
    activity: Table<Activity>,
    entries: Table<Entry>,
    wall: Table<Task>,
    tls: Tls,
    scratch: [u8; 65536],
    last: u64,
    reconciled: u64,
    cursor: usize,
    wall_cursor: usize,
    async_cursor: u32,
}
struct Sampler {
    busy: AtomicBool,
    state: UnsafeCell<State>,
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_new() -> *mut Sampler {
    // Every field admits the zero-filled initial representation.
    map(size_of::<Sampler>(), -1).max(0) as *mut Sampler
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_drop(s: *mut Sampler) {
    if !s.is_null() {
        for e in (*(*s).state.get()).entries.iter() {
            e.close()
        }
        s.drop_in_place();
        unmap(s, size_of::<Sampler>());
    }
}
impl Sampler {
    unsafe fn with<T: Default>(s: *const Self, f: impl FnOnce(&mut State) -> T) -> T {
        let Some(s) = s.as_ref().filter(|s| !s.busy.swap(true, Acquire)) else {
            return T::default();
        };
        let result = f(&mut *s.state.get());
        s.busy.store(false, Release);
        result
    }
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_count(s: *const Sampler, idle: bool) -> usize {
    Sampler::with(s, |v| if idle { v.activity.len } else { v.entries.len })
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_tls(s: *mut Sampler, pid: i32, tid: i32) -> u64 {
    Sampler::with(s, |v| v.tls.resolve(pid, tid))
}
#[no_mangle]
unsafe extern "C" fn bpftime_perf_event_poll(s: *mut Sampler, ctx: Ptr, only_async: bool) -> usize {
    Sampler::with(s, |v| {
        let count = drain_async(ctx, &mut v.async_cursor);
        if !only_async {
            v.poll(ctx)
        }
        count
    })
}

impl State {
    unsafe fn poll(&mut self, ctx: Ptr) {
        self.drain(ctx);
        let now = bpftime_rs_clock(1);
        if now.wrapping_sub(self.last) < 5_000_000 {
            return;
        }
        self.last = now;
        self.specs.len = 0;
        let mut i = bpftime_next_live(0);
        while i >= 0 {
            let link = bpftime_handler(i, 2).as_ref();
            i = bpftime_next_live(i + 1);
            let Some(l) = link else { continue };
            let pe = bpftime_handler(l.id, 4);
            if pe.is_null()
                || !AtomicBool::from_ptr((&raw const (*pe).enabled).cast_mut()).load(Acquire)
            {
                continue;
            }
            let Some(sw) = bpftime_perf_data(l.id).as_ref() else {
                continue;
            };
            let same =
                |s: &Spec| s.prog == l.ty && s.config == sw.config && s.target == sw.target_pid;
            if matches!(sw.config, 0 | 1) && !self.specs.iter().any(same) {
                self.specs.push(Spec {
                    prog: l.ty,
                    config: sw.config,
                    target: sw.target_pid,
                    rate: sw.sample_period_or_freq,
                    freq: sw.is_freq,
                });
            }
        }
        if self.specs.len == 0 {
            if self.entries.len + self.wall.len != 0 {
                for e in self.entries.iter() {
                    e.close()
                }
                (self.entries.len, self.wall.len, self.activity.len) = (0, 0, 0);
                (self.tls.cache.len, self.tls.scans.len) = (0, 0);
                (self.cursor, self.wall_cursor, self.reconciled) = (0, 0, 0);
            }
            return;
        }
        if self.reconciled == 0 || now.wrapping_sub(self.reconciled) >= SECOND / 2 {
            self.reconciled = now;
            bpftime_ctx_run(ctx, 2, -1);
            self.reconcile(now);
        }
        self.drain(ctx);
        self.sample_wall(ctx);
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::env;

    #[test]
    fn comm_and_cpu_ticks() {
        let line = b"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0";
        assert_eq!(ticks(line), Some(579));
        assert_eq!(ticks(b"broken_stat_line"), None);
    }
    #[test]
    fn stack_and_ring_sizes() {
        let stack = "BPFTIME_PERF_STACK_BYTES";
        let pages = "BPFTIME_PERF_RING_PAGES";
        env::remove_var(stack);
        env::remove_var(pages);
        unsafe {
            assert_eq!(bpftime_perf_event_stack(), 8192);
            for (bytes, page, n) in [
                (8192, 4096, 16),
                (8192, 65536, 1),
                (65528, 65536, 4),
                (32768, 4096, 32),
                (65528, 4096, 64),
            ] {
                assert_eq!(bpftime_perf_event_pages(bytes, page), n);
            }
            for (s, n) in [
                ("24581", 24576),
                ("128", 1024),
                ("999999", 65528),
                ("invalid", 8192),
                (" -1", 8192),
            ] {
                env::set_var(stack, s);
                assert_eq!(bpftime_perf_event_stack(), n);
            }
            for (s, n) in [("20", 32), ("999999", 1024), ("bogus", 16)] {
                env::set_var(pages, s);
                assert_eq!(bpftime_perf_event_pages(8192, 4096), n);
            }
        }
        env::remove_var(stack);
        env::remove_var(pages);
    }
}
