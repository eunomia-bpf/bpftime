// SPDX-License-Identifier: MIT
pub use bpftime_attach_common::linux;
pub use bpftime_attach_common::linux::raw;
pub mod os;
mod sample;
mod tls;
use core::{
    cell::UnsafeCell,
    ffi::{c_char, CStr},
    ptr::null,
    sync::atomic::{AtomicBool, AtomicU64, Ordering::*},
};
use os::*;
use sample::*;
use tls::Tls;

const SECOND: u64 = 1_000_000_000;
type Ptr = *mut u8;
type Name = *const c_char;
type Comm = [c_char; 16];
use bpftime_runtime::*;
unsafe extern "C" {
    safe fn getpagesize() -> i32;
    fn getenv(name: Name) -> Name;
}
fn env(name: &CStr, default: u64) -> u64 {
    let p = unsafe { getenv(name.as_ptr()) };
    if p.is_null() {
        return default;
    }
    number(unsafe { CStr::from_ptr(p) }.to_bytes(), 10)
        .filter(|&v| v != 0)
        .unwrap_or(default)
}
#[forbid(unsafe_code)]
fn stack_bytes() -> u32 {
    env(c"BPFTIME_PERF_STACK_BYTES", 8192).clamp(1024, 65528) as u32 & !7
}
#[forbid(unsafe_code)]
fn ring_pages(stack: u32, page: usize) -> usize {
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
        if s.ready.load(Acquire) == 0 {
            continue;
        }
        let Some(_guard) = slot.lock.take() else {
            continue;
        };
        if s.ready.load(Acquire) == 0 {
            continue;
        }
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
                let fd = s.target_prog_fd;
                exec(ctx, fd, s.target_ticket, &sample, &mut data[..n]);
                depth.write(prev);
                restore_vcpu(saved);
            }
            drained += 1;
            ring.consumed.fetch_add(1, Relaxed);
        }
        s.executing.store(0, Relaxed);
        s.ready.store(0, Release);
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
impl Spec {
    fn key(&self) -> (i32, i64, i32) {
        (self.prog, self.config, self.target)
    }

    // The poller holds the runtime session for the entire handler scan.
    unsafe fn from_link(fd: i32) -> Option<Self> {
        let link = bpftime_handler(fd, 2).as_ref()?;
        let event = core::ptr::NonNull::new(bpftime_handler(link.id, 4).cast_mut())?;
        let enabled = AtomicBool::from_ptr(&raw mut (*event.as_ptr()).enabled);
        if !enabled.load(Acquire) {
            return None;
        }
        let sw = bpftime_perf_data(link.id).as_ref()?;
        matches!(sw.config, 0 | 1).then_some(Self {
            prog: link.ty,
            config: sw.config,
            target: sw.target_pid,
            rate: sw.sample_period_or_freq,
            freq: sw.is_freq,
        })
    }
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
        s.drop_in_place();
        unmap(s, size_of::<Sampler>());
    }
}
impl Sampler {
    fn with<T: Default>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        if self.busy.swap(true, Acquire) {
            return T::default();
        }
        // Only the thread that acquired busy may borrow the state.
        let result = f(unsafe { &mut *self.state.get() });
        self.busy.store(false, Release);
        result
    }
    pub fn counts(&self) -> (usize, usize) {
        self.with(|v| (v.entries.len(), v.activity.len()))
    }
    pub fn tls(&self, pid: i32, tid: i32) -> u64 {
        self.with(|v| v.tls.resolve(pid, tid))
    }
}
/// # Safety
/// Keep the sampler and the attachment context live during dispatch.
pub unsafe fn bpftime_perf_event_poll(s: *mut Sampler, ctx: Ptr, only_async: bool) -> usize {
    let Some(s) = (unsafe { s.as_ref() }) else {
        return 0;
    };
    s.with(|v| {
        let count = unsafe { drain_async(ctx) };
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
            unsafe { exec(ctx, spec.prog, 0, &sample, &mut data) };
        };
        v.drain(emit);
        let now = clock(1);
        if now.wrapping_sub(v.last) < 5_000_000 {
            return count;
        }
        v.last = now;
        v.specs.clear();
        let mut i = bpftime_next_live(0);
        while i >= 0 {
            let spec = unsafe { Spec::from_link(i) };
            i = bpftime_next_live(i + 1);
            if let Some(spec) = spec {
                v.specs.find_or_push(|s| s.key() == spec.key(), spec);
            }
        }
        if v.specs.is_empty() {
            if v.entries.len() + v.wall.len() != 0 {
                v.entries.clear();
                v.wall.clear();
                v.activity.clear();
                v.tls.cache.clear();
                v.tls.scans.clear();
                (v.cursor, v.wall_cursor, v.reconciled) = (0, 0, 0);
            }
            return count;
        }
        if v.reconciled == 0 || now.wrapping_sub(v.reconciled) >= SECOND / 2 {
            v.reconciled = now;
            unsafe { bpftime_ctx_run(ctx.cast(), 2, -1) };
            v.reconcile(now);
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
        assert_eq!(stack_bytes(), 8192);
        for (bytes, page, n) in [
            (8192, 4096, 16),
            (8192, 65536, 1),
            (65528, 65536, 4),
            (32768, 4096, 32),
            (65528, 4096, 64),
        ] {
            assert_eq!(ring_pages(bytes, page), n);
        }
        for (s, n) in [
            ("24581", 24576),
            ("128", 1024),
            ("999999", 65528),
            ("invalid", 8192),
            (" -1", 8192),
        ] {
            env::set_var(stack, s);
            assert_eq!(stack_bytes(), n);
        }
        for (s, n) in [("20", 32), ("999999", 1024), ("bogus", 16)] {
            env::set_var(pages, s);
            assert_eq!(ring_pages(8192, 4096), n);
        }
        env::remove_var(stack);
        env::remove_var(pages);
    }
}
