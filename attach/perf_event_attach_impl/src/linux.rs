// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux software perf-event sampler, collector tables, and ring draining.
//! Pure-safe scheduling/reconciliation and `/proc`/TLS/unwind helpers live in
//! `#![forbid(unsafe_code)]` submodules.

use bpftime_runtime::sys::abi::{PROT_READ, PROT_WRITE};
use bpftime_runtime::*;
pub use bpftime_runtime::{linux, linux as sys, sys::raw};
use core::{ffi::c_char, marker::PhantomData, ptr, sync::atomic::Ordering::*, sync::atomic::*};
use linux::{MappedRegion, OwnedFd};

mod reconcile;
mod unwind;

use reconcile::{Activity, Task};
use unwind::*;

const SECOND: u64 = 1_000_000_000;
const X86: bool = cfg!(target_arch = "x86_64");
type Comm = [c_char; 16];
type Meta = (u32, u32, Comm); // (task_flags, nr_threads, comm)

fn nonzero<T: From<u8> + Eq>(value: T, default: T) -> T {
    if value == T::from(0) {
        default
    } else {
        value
    }
}

fn run_sample<T>(fd: i32, ticket: u64, mut sample: PerfSample, comm: &Comm, data: &mut [T]) {
    if comm[0] != 0 {
        sample.comm = comm.as_ptr();
    }
    unsafe { exec_sample(fd, ticket, &sample, data) };
}

fn drain_async() -> usize {
    let (raw_ring, state) = (bpftime_async_ring(), some_or_return!(thread_state(), 0));
    let ring = some_or_return!(unsafe { raw_ring.as_ref() }, 0);
    let mut drained = 0;
    // Until we hold the lease a producer may still be writing the payload.
    let take_slot = |slot_idx| {
        let slot = unsafe { ring_slot(raw_ring, slot_idx).as_ref()? };
        let guard = slot.lock.take_if(|| slot.frame.ready.load(Acquire) != 0)?;
        Some((slot_idx, &slot.frame, guard))
    };
    for (slot_idx, frame, _guard) in (0..ring.capacity as i32).filter_map(take_slot) {
        if frame.executing.swap(1, Relaxed) != 0 {
            ring.dead_skipped.fetch_add(1, Relaxed);
        } else {
            let ctx_len = frame.ctx_len as usize;
            if frame.target_ticket != 0 && (1..=frame.ctx_buf.len()).contains(&ctx_len) {
                let (mut data, vcpu) = (frame.ctx_buf, ring.real_ncpu as i32 + slot_idx);
                let saved = override_vcpu(if frame.tail_call_depth > 0 { vcpu } else { -1 });
                let stack = (frame.stack_len != 0).then(|| ring_stack(raw_ring, slot_idx));
                let sample = PerfSample {
                    pid: frame.pid,
                    tid: frame.tid,
                    fsbase: frame.fsbase,
                    stack_rsp: frame.stack_rsp,
                    stack_data: stack.unwrap_or_default(),
                    stack_len: frame.stack_len as usize,
                    ktime_ns: frame.ktime_ns,
                    has_cookie: frame.has_cookie != 0,
                    attach_cookie: frame.attach_cookie,
                    func_ip: frame.func_ip,
                    ..PerfSample::default()
                };
                let prev = state.depth.replace(frame.tail_call_depth.into());
                let (prog_fd, ticket) = (frame.target_prog_fd, frame.target_ticket);
                run_sample(prog_fd, ticket, sample, &frame.comm, &mut data[..ctx_len]);
                state.depth.set(prev);
                restore_vcpu(saved);
            }
            drained += 1;
            ring.consumed.fetch_add(1, Relaxed);
        }
        frame.executing.store(0, Relaxed);
        frame.ready.store(0, Release);
    }
    drained
}

// Per-PID /proc TLS cache: (pid, tid, fsbase) and (pid, tls_backoff).
struct Tls(Table<(i32, i32, u64)>, Table<(i32, u64)>);

// Static scratch holds one perf sample; TLS scans allocate their 128 KiB
// read window transiently so static Sampler stays at ~64 KiB .bss.
struct State {
    activity: Table<Activity>,
    entries: Table<Entry>,
    tls: Tls,
    scratch: [u8; 65536],
    times: [u64; 2], // [last_poll, last_reconcile]
    cursor: usize,
}

// The collector starts with empty tables, counters and scratch space.
// The existing busy flag gives one poller exclusive access to the collector.
pub struct Sampler(AtomicBool, Bss<State>);
impl Sampler {
    pub const fn empty() -> Self {
        let state = State {
            activity: Table::EMPTY,
            entries: Table::EMPTY,
            tls: Tls::EMPTY,
            scratch: [0; 65536],
            times: [0; 2],
            cursor: 0,
        };
        Self(AtomicBool::new(false), Bss::new(state))
    }

    // A busy collector still owns its session. The owner retries on return.
    pub fn finish(&'static self) {
        // No further access is possible once busy stays set.
        if !self.0.swap(true, AcqRel) {
            let state = unsafe { &mut *self.1 .0.get() };
            release_samples();
            (state.activity, state.entries, state.tls) = (Table::EMPTY, Table::EMPTY, Tls::EMPTY);
        }
    }

    #[cfg(all(test, feature = "native-tests"))]
    fn with<T: Default>(&self, func: impl FnOnce(&mut State) -> T) -> T {
        try_with(&self.0, || func(unsafe { &mut *self.1 .0.get() }))
    }

    // Check admission inside the same guard that excludes finish.
    pub fn poll_if(&self, only_async: bool, active: impl FnOnce() -> bool) -> usize {
        try_with(&self.0, || {
            unsafe { &mut *self.1 .0.get() }.poll(only_async, active)
        })
    }
}

// Private collector tables retain capacity between scans. Mapping failure
// skips the new item without losing live descriptors or existing samples.
// All-zero EMPTY keeps static Sampler in .bss NOBITS (zero .data bytes).
struct Table<T: Default>(Option<MappedRegion>, usize, usize, PhantomData<T>);
// Every allocated slot holds a resource-free default or live value,
// eliminating raw pointer writes and manual `drop_in_place` calls.
impl<T: Default> core::ops::Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.base().as_ptr(), self.1) }
    }
}
impl<T: Default> Drop for Table<T> {
    fn drop(&mut self) {
        self.items_mut().fill_with(T::default);
    }
}
impl<T: Default> Table<T> {
    const EMPTY: Self = Self(None, 0, 0, PhantomData);
    fn base(&self) -> ptr::NonNull<T> {
        let raw = self.0.as_ref().and_then(|m| ptr::NonNull::new(m.as_ptr()));
        raw.map_or(ptr::NonNull::dangling(), ptr::NonNull::cast)
    }
    fn items_mut(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.base().as_ptr(), self.1) }
    }
    fn push(&mut self, value: T) -> Option<&mut T> {
        if self.1 == self.2 {
            let cap = self.1.checked_mul(2)?.max(64);
            let map = MappedRegion::writable(cap.checked_mul(size_of::<T>())?).ok()?;
            let dst = map.as_ptr().cast::<core::mem::MaybeUninit<T>>();
            return_if!(!dst.is_aligned(), None);
            // Move live values into the new mapping before releasing the previous one.
            let slots = unsafe { core::slice::from_raw_parts_mut(dst, cap) };
            let old = self.items_mut();
            for (idx, slot) in slots.iter_mut().enumerate() {
                slot.write(old.get_mut(idx).map_or_else(T::default, core::mem::take));
            }
            (self.0, self.2) = (Some(map), cap);
        }
        // All capacity slots are already initialized, so pushing is a plain assignment.
        self.1 += 1;
        let slot = self.items_mut().last_mut()?;
        *slot = value;
        Some(slot)
    }
    fn insert<K: Eq>(&mut self, value: T, key: impl Fn(&T) -> K) -> Option<&mut T> {
        match self.iter().position(|item| key(item) == key(&value)) {
            Some(idx) => self.items_mut().get_mut(idx),
            None => self.push(value),
        }
    }
    fn retain(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        let items = self.items_mut();
        let mut kept = 0;
        for idx in 0..items.len() {
            if items.get_mut(idx).is_some_and(&mut keep) {
                if let Some((head, tail)) = items.split_at_mut_checked(idx) {
                    if let (Some(dst), Some(src)) = (head.get_mut(kept), tail.first_mut()) {
                        core::mem::swap(dst, src);
                    }
                }
                kept += 1;
            }
        }
        // Reset removed entries to release owned mappings and file descriptors.
        if let Some(tail) = items.get_mut(kept..) {
            tail.fill_with(T::default);
        }
        self.1 = kept;
    }
}

// perf_event_attr v3 through clockid. IP, TID, TIME, REGS_USER, STACK_USER.
fn open_event(tid: i32, [cfg, rate, kind, fl, reg, sz]: [u64; 6]) -> Result<OwnedFd, i32> {
    let attr = [1 | (96 << 32), cfg, rate, kind, 0, fl, 0, 0, 0, 0, reg, sz];
    // SAFETY: `attr` is a complete 96-byte `perf_event_attr` v3 layout.
    let fd = unsafe { sys!(SYS_PERF_EVENT_OPEN, attr.as_ptr(), tid, -1i32, -1i32, 8) };
    unsafe { OwnedFd::from_raw(fd as i32) }.ok_or(fd as i32)
}

// A ring owns its mapping and fd together. Its data follows the metadata page.
#[derive(Default)]
struct Entry {
    task: Task,
    map: Option<MappedRegion>,
    _fd: Option<OwnedFd>,
    size: usize,
    clock: bool,
}
fn open_entry(task: Task, page: usize, mut pages: usize, stack: u32) -> Result<Entry, i32> {
    let flags = (1 << 5) | (1 << 6) | ((task.freq as u64) << 10);
    let (config, rate) = (task.event.1 as u64, task.rate);
    let open = |clock: u64| {
        let (flags, size) = (flags | (clock << 25), stack as u64 | (clock << 32));
        open_event(task.tid, [config, rate, 7 | (3 << 12), flags, MASK, size])
    };
    let result = open(1);
    let clock = !matches!(result, Err(-22));
    let _fd = if clock { result } else { open(0) }.map_err(|_| 0)?;
    // Header, IP, PID/TID, time, ABI, registers, stack size, data and dyn_size.
    // Leave one byte free so the ring can distinguish full from empty.
    let min = ((size_of::<[u64; REGS + 7]>() + stack as usize) / page + 1).next_power_of_two();
    let map = loop {
        match MappedRegion::shared(&_fd, (pages + 1) * page, PROT_READ | PROT_WRITE, 0) {
            Err(-1) if pages > min => pages /= 2,
            other => break other?,
        }
    };
    return_if!(page < 1040 || map.as_ptr().is_null(), Err(0));
    Ok(Entry {
        task,
        map: Some(map),
        _fd: Some(_fd),
        size: pages * page,
        clock,
    })
}

impl State {
    fn poll(&mut self, only_async: bool, active: impl FnOnce() -> bool) -> usize {
        return_if!(!active(), 0);
        let count = drain_async();
        return_if!(only_async, count);
        self.drain();
        let now = clock(1);
        return_if!(now.wrapping_sub(self.times[0]) < 5_000_000, count);
        self.times[0] = now;
        // The poller holds the runtime session for the entire handler scan.
        let link = |fd| {
            let (event, prog) = handler_fields(fd, 2, |hdr| (hdr.id, hdr.ty))?;
            enabled_event_target(event)?;
            let sw = perf_data(event)?;
            let freq = sw.is_freq.load(Acquire);
            let raw = sw.sample_period_or_freq.load(Acquire);
            matches!(sw.config, 0 | 1).then_some(Task {
                event: (prog, sw.config),
                target: sw.target_pid.load(Acquire),
                rate: nonzero(raw, if freq { 20 } else { SECOND / 20 }),
                freq,
                ..Task::default()
            })
        };
        let mut links = live_fds().filter_map(link).peekable();
        let empty = links.peek().is_none();
        let idle = self.entries.is_empty() && self.activity.is_empty() && self.times[1] == 0;
        return_if!(empty && idle, count);
        if empty || self.times[1] == 0 || now.wrapping_sub(self.times[1]) >= SECOND / 2 {
            let mut specs = Table::EMPTY;
            links.for_each(|spec| _ = specs.insert(spec, |item| (item.event, item.target)));
            let mut reconcile = |slots: &[AtomicI32]| self.reconcile(&specs, slots, now);
            with_pid_slots(false, &mut reconcile).unwrap_or_else(|| reconcile(&[]));
        }
        if !empty {
            self.drain();
        }
        count
    }

    fn drain(&mut self) {
        let (total, page) = (self.entries.len(), sys::getpagesize().max(1) as usize);
        return_if!(total == 0);
        let start = self.cursor % total;
        self.cursor = (start + 1) % total;
        let (mut left, budget) = (256usize, (256 / total).max(4));
        let mut iter = self.entries.iter().cycle().skip(start).take(total);
        iter.any(|entry| {
            // The collector owns the mapping. Only copy published bytes before releasing tail.
            // perf_event_mmap_page publishes data_head and data_tail at 1024.
            let base = some_or_return!(entry.map.as_ref(), false).as_ptr();
            let [published, consumed]: &[AtomicU64; 2] = unsafe { &*base.add(1024).cast() };
            let (head, mut tail) = (published.load(Acquire), consumed.load(Relaxed));
            return_if!(tail >= head, false);
            let read = |at: u64, out: &mut [u8]| {
                return_if!(out.len() > entry.size || out.len() as u64 > head.saturating_sub(at));
                let pos = at as usize & (entry.size - 1);
                let (first, second) = out.split_at_mut(out.len().min(entry.size - pos));
                // Copy only published ranges. The producer owns the rest.
                let ring = base.wrapping_add(page);
                for (src, dst) in [(ring.wrapping_add(pos), first), (ring, second)] {
                    unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
                }
            };
            let (mut header, remaining) = ([0; 8], left.saturating_sub(budget));
            while tail < head && left > remaining {
                read(tail, &mut header);
                let raw = u64::from_ne_bytes(header);
                let len = (raw >> 48) as usize;
                if len < 8 || len > entry.size || len as u64 > head - tail {
                    tail = head;
                    break;
                }
                if raw as u32 == 9 && len <= self.scratch.len() {
                    let rec = &mut self.scratch[..len];
                    read(tail, rec);
                    if let Some((task, regs, ktime_ns, stack)) =
                        sample(entry.task, entry.clock, rec)
                    {
                        let mut data = registers(regs, if task.freq { 0 } else { task.rate });
                        let sample = PerfSample {
                            pid: task.pid,
                            tid: task.tid,
                            fsbase: self.tls.resolve(task.pid, task.tid),
                            stack_rsp: regs[SP] as usize,
                            stack_data: stack.first().map_or(ptr::null(), ptr::from_ref),
                            stack_len: stack.len(),
                            ktime_ns,
                            task_flags: task.meta.0,
                            nr_threads: task.meta.1,
                            ..PerfSample::default()
                        };
                        run_sample(task.event.0, 0, sample, &task.meta.2, &mut data);
                    }
                    left -= 1;
                }
                tail += len as u64;
            }
            consumed.store(tail, Release);
            left == 0
        });
    }
}

#[cfg(all(test, feature = "native-tests"))]
fn page() -> usize {
    sys::getpagesize().max(1) as usize
}

#[cfg(all(test, feature = "native-tests"))]
const PERF_SIZES: (&str, &str) = ("BPFTIME_PERF_STACK_BYTES", "BPFTIME_PERF_RING_PAGES");

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/software_test.rs"]
mod software;
