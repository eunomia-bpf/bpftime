// SPDX-License-Identifier: MIT
include!("../../common/src/sys.rs");
pub mod os;
mod sample;
mod tls;
use core::{
    cell::UnsafeCell,
    ffi::{c_char, CStr},
    ptr::null,
    sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::*},
};
use os::*;
use sample::*;
use tls::Tls;

const SECOND: u64 = 1_000_000_000;
type Ptr = *mut u8;
type Name = *const c_char;
type Comm = [c_char; 16];
use bpftime_runtime::*;
extern "C" {
    fn getpagesize() -> i32;
    fn getenv(name: *const c_char) -> *const c_char;
}
fn env(name: &CStr, default: u64) -> u64 {
    let p = unsafe { getenv(name.as_ptr()) };
    if p.is_null() {
        return default;
    }
    let text = unsafe { CStr::from_ptr(p) };
    number(text.to_bytes(), 10)
        .filter(|&v| v != 0)
        .unwrap_or(default)
}
#[forbid(unsafe_code)]
fn bpftime_perf_event_stack() -> u32 {
    env(c"BPFTIME_PERF_STACK_BYTES", 8192).clamp(1024, 65528) as u32 & !7
}
#[forbid(unsafe_code)]
fn bpftime_perf_event_pages(stack: u32, page: usize) -> usize {
    let ps = if page == 0 { 4096 } else { page };
    let n = env(c"BPFTIME_PERF_RING_PAGES", 65536usize.div_ceil(ps) as u64);
    (n as usize)
        .max(((stack as usize + 4096) * 2).div_ceil(ps))
        .min(1024)
        .next_power_of_two()
}
#[forbid(unsafe_code)]
fn comm_ptr(name: &Comm) -> Name {
    match name[0] {
        0 => null(),
        _ => name.as_ptr(),
    }
}
unsafe fn exec<T>(ctx: Ptr, fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    let tls = helper_tls();
    if tls.is_null() {
        return;
    }
    let slot = &raw mut (*tls).sample;
    let old = slot.replace(sample);
    let len = size_of_val(data);
    bpftime_exec_sample(ctx.cast(), fd, ticket, data.as_mut_ptr().cast(), len);
    slot.write(old);
}
unsafe fn drain_async(ctx: Ptr) -> usize {
    let raw_ring = bpftime_async_ring();
    let Some(ring) = raw_ring.as_ref() else {
        return 0;
    };
    let tls = helper_tls();
    if tls.is_null() {
        return 0;
    }
    let mut drained = 0;
    for i in 0..ring.capacity as i32 {
        let Some(slot) = ring_slot(raw_ring, i).as_ref() else {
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
                let n = s.ctx_len as usize;
                if s.target_ticket != 0 && n > 0 && n <= s.ctx_buf.len() {
                    let mut data = s.ctx_buf;
                    let depth = &raw mut (*tls).depth;
                    let prev = depth.replace(s.tail_call_depth.into());
                    let vcpu = ring.real_ncpu as i32 + i;
                    let saved = override_vcpu(if s.tail_call_depth > 0 { vcpu } else { -1 });
                    let sample = PerfSample {
                        pid: s.pid,
                        tid: s.tid,
                        fsbase: s.fsbase,
                        stack_rsp: s.stack_rsp,
                        stack_data: match s.stack_len {
                            0 => null(),
                            _ => ring_stack(raw_ring, i),
                        },
                        stack_len: s.stack_len as usize,
                        comm: comm_ptr(&s.comm),
                        ktime_ns: s.ktime_ns,
                        has_cookie: s.has_cookie != 0,
                        attach_cookie: s.attach_cookie,
                        func_ip: s.func_ip,
                    };
                    let ticket = s.target_ticket;
                    exec(ctx, s.target_prog_fd, ticket, &sample, &mut data[..n]);
                    depth.write(prev);
                    restore_vcpu(saved);
                }
                drained += 1;
                ring.consumed.fetch_add(1, Relaxed);
            }
            s.executing.store(0, Relaxed);
            s.ready.store(0, Release);
        }
        slot.lock.release();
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
}
pub struct Sampler {
    busy: AtomicBool,
    state: UnsafeCell<State>,
}
pub fn bpftime_perf_event_new() -> *mut Sampler {
    // Every field admits the zero-filled initial representation.
    map(size_of::<Sampler>(), -1).max(0) as *mut Sampler
}
/// # Safety
/// The caller owns the sampler and has stopped all users.
pub unsafe fn bpftime_perf_event_drop(s: *mut Sampler) {
    if !s.is_null() {
        for e in (*(*s).state.get()).entries.iter() {
            e.close()
        }
        s.drop_in_place();
        unmap(s, size_of::<Sampler>());
    }
}
impl Sampler {
    fn with<T: Default>(s: Option<&Self>, f: impl FnOnce(&mut State) -> T) -> T {
        let Some(s) = s.filter(|s| !s.busy.swap(true, Acquire)) else {
            return T::default();
        };
        // Only the thread that acquired busy may borrow the state.
        let result = f(unsafe { &mut *s.state.get() });
        s.busy.store(false, Release);
        result
    }
}
/// # Safety
/// The sampler must be null or live throughout the call.
pub unsafe fn bpftime_perf_event_count(s: *const Sampler, idle: bool) -> usize {
    let s = s.as_ref();
    Sampler::with(s, |v| if idle { v.activity.len } else { v.entries.len })
}
/// # Safety
/// The sampler must be null or live throughout the call.
pub unsafe fn bpftime_perf_event_tls(s: *mut Sampler, pid: i32, tid: i32) -> u64 {
    Sampler::with(s.as_ref(), |v| v.tls.resolve(pid, tid))
}
/// # Safety
/// Keep the sampler and the attachment context live during dispatch.
pub unsafe fn bpftime_perf_event_poll(s: *mut Sampler, ctx: Ptr, only_async: bool) -> usize {
    Sampler::with(s.as_ref(), |v| {
        let count = drain_async(ctx);
        if only_async {
            return count;
        }
        let emit = |tls: &mut Tls, (task, regs, time, stack): Frame, name: &Comm| {
            let Task { pid, tid, spec, .. } = task;
            let mut data = registers(regs, if spec.freq { 0 } else { spec.rate });
            let sample = PerfSample {
                pid,
                tid,
                fsbase: tls.resolve(pid, tid),
                stack_rsp: regs[SP] as usize,
                stack_data: match stack {
                    [] => null(),
                    _ => stack.as_ptr(),
                },
                stack_len: stack.len(),
                comm: comm_ptr(name),
                ktime_ns: time,
                has_cookie: false,
                attach_cookie: 0,
                func_ip: 0,
            };
            exec(ctx, spec.prog, 0, &sample, &mut data);
        };
        v.drain(emit);
        let now = clock(1);
        if now.wrapping_sub(v.last) < 5_000_000 {
            return count;
        }
        v.last = now;
        v.specs.len = 0;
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
            if matches!(sw.config, 0 | 1) && !v.specs.iter().any(same) {
                v.specs.push(Spec {
                    prog: l.ty,
                    config: sw.config,
                    target: sw.target_pid,
                    rate: sw.sample_period_or_freq,
                    freq: sw.is_freq,
                });
            }
        }
        if v.specs.len == 0 {
            if v.entries.len + v.wall.len != 0 {
                for e in v.entries.iter() {
                    e.close()
                }
                (v.entries.len, v.wall.len, v.activity.len) = (0, 0, 0);
                (v.tls.cache.len, v.tls.scans.len) = (0, 0);
                (v.cursor, v.wall_cursor, v.reconciled) = (0, 0, 0);
            }
            return count;
        }
        if v.reconciled == 0 || now.wrapping_sub(v.reconciled) >= SECOND / 2 {
            v.reconciled = now;
            bpftime_ctx_run(ctx.cast(), 2, -1);
            v.reconcile(now, || pid_slots(false));
        }
        v.drain(emit);
        v.sample_wall(emit);
        count
    })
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
        env::remove_var(stack);
        env::remove_var(pages);
    }
}
