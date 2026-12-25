// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux software perf-event sampler, collector tables, and ring draining.
//! Pure-safe `/proc` helpers, TLS discovery, record decoding, and wall-clock
//! unwinding live in the `#![forbid(unsafe_code)]` `unwind` submodule.

pub use bpftime_attach_common::{linux, sys, sys::raw};
use bpftime_runtime::*;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use core::{cell::UnsafeCell, ffi::c_char, marker::PhantomData, ptr};
use linux::{MappedRegion, OwnedFd};

mod unwind;

use unwind::*;

const SECOND: u64 = 1_000_000_000;
const X86: bool = cfg!(target_arch = "x86_64");
type Comm = [c_char; 16];

fn page() -> usize {
    sys::getpagesize().max(1) as usize
}

fn nonzero<T: From<u8> + Eq>(value: T, default: T) -> T {
    return_if!(value == 0.into(), default);
    value
}

// Zero-sized witness proving the runtime session is live under Sampler::busy.
struct Session(());

fn drain_async(_session: &Session) -> usize {
    let raw_ring = bpftime_async_ring();
    let tls = some_or_return!(ptr::NonNull::new(helper_tls()), 0);
    let ring = some_or_return!(unsafe { raw_ring.as_ref() }, 0);
    let mut drained = 0;
    // Until we hold the lease a producer may still be writing the payload.
    let take = |i| {
        let slot = unsafe { ring_slot(raw_ring, i).as_ref() }?;
        let guard = slot.lock.take_if(|| slot.frame.ready.load(Acquire) != 0)?;
        Some((i, slot, guard))
    };
    for (i, slot, _guard) in (0..ring.capacity as i32).filter_map(take) {
        let s = &slot.frame;
        if s.executing.load(Relaxed) != 0 {
            ring.dead_skipped.fetch_add(1, Relaxed);
        } else {
            s.executing.store(1, Relaxed);
            let n = s.ctx_len as usize;
            if s.target_ticket != 0 && n > 0 && n <= s.ctx_buf.len() {
                let mut data = s.ctx_buf;
                let vcpu = ring.real_ncpu as i32 + i;
                let saved = override_vcpu(if s.tail_call_depth > 0 { vcpu } else { -1 });
                let stack = (s.stack_len != 0).then(|| ring_stack(raw_ring, i));
                let sample = PerfSample {
                    pid: s.pid,
                    tid: s.tid,
                    fsbase: s.fsbase,
                    stack_rsp: s.stack_rsp,
                    stack_data: stack.unwrap_or_default(),
                    stack_len: s.stack_len as usize,
                    comm: comm_ptr(&s.comm),
                    ktime_ns: s.ktime_ns,
                    has_cookie: s.has_cookie != 0,
                    attach_cookie: s.attach_cookie,
                    func_ip: s.func_ip,
                };
                let depth = unsafe { &raw mut (*tls.as_ptr()).depth };
                let prev = unsafe { depth.replace(s.tail_call_depth.into()) };
                unsafe { exec_sample(s.target_prog_fd, s.target_ticket, &sample, &mut data[..n]) };
                unsafe { depth.write(prev) };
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

fn comm_ptr(name: &[c_char]) -> *const c_char {
    return_if!(name[0] == 0, ptr::null());
    name.as_ptr()
}

#[derive(Clone, Copy, Default)]
struct Task {
    event: (i32, i64), // program and software counter
    target: i32,
    pid: i32,
    tid: i32,
    rate: u64,
    freq: bool,
    delta: u64,
    due: u64,
}

// Per-TID counters are shared by all subscriptions for that thread.
#[derive(Default)]
struct Activity {
    tid: i32,
    generation: u64,
    ticks: u64,
    delta: u64,
    idle: u32,
}

// Static scratch holds one perf sample or wall stack; TLS scans allocate
// their 128 KiB read window transiently so static Sampler stays at ~64 KiB .bss.
struct State {
    activity: Table<Activity>,
    entries: Table<Entry>,
    wall: Table<Task>,
    exec_maps: Table<(u64, u64)>,
    tls: Tls,
    scratch: [u8; 65536],
    last: u64,
    reconciled: u64,
    cursor: usize,
    wall_cursor: usize,
}

// The collector starts with empty tables, counters and scratch space.
pub struct Sampler {
    busy: AtomicBool,
    state: UnsafeCell<State>,
}
// The existing busy flag gives one poller exclusive access to the collector.
unsafe impl Sync for Sampler {}
impl Sampler {
    pub const fn empty() -> Self {
        Self {
            busy: AtomicBool::new(false),
            state: UnsafeCell::new(State {
                activity: Table::EMPTY,
                entries: Table::EMPTY,
                wall: Table::EMPTY,
                exec_maps: Table::EMPTY,
                tls: Tls {
                    cache: Table::EMPTY,
                    scans: Table::EMPTY,
                },
                scratch: [0; 65536],
                last: 0,
                reconciled: 0,
                cursor: 0,
                wall_cursor: 0,
            }),
        }
    }

    // A busy collector still owns its session. The owner retries on return.
    pub fn finish(&'static self) {
        return_if!(self.busy.swap(true, AcqRel));
        release_samples();
        // No further access is possible once busy stays set.
        unsafe { self.state.get().drop_in_place() };
    }

    fn with<T: Default>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        // Only the thread that acquired busy may borrow the state.
        try_with(&self.busy, || f(unsafe { &mut *self.state.get() }))
    }

    // Check admission inside the same guard that excludes finish.
    /// # Safety
    /// Keep the runtime session live during dispatch and until finish succeeds.
    pub unsafe fn poll_if(&self, only_async: bool, active: impl FnOnce() -> bool) -> usize {
        self.with(|v| {
            return_if!(!active(), 0);
            v.poll(&Session(()), only_async)
        })
    }
}

pub mod os {
    pub use super::unwind::{ids, proc_file, read, same_uid};
    pub use bpftime_attach_common::{number, sys::vm_read as copy};
}

// glibc tcbhead_t has two self pointers. Verify the tid offset on
// this thread and validate every candidate against the target task list.
fn tid_offset() -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        let base: *const u8;
        unsafe { core::arch::asm!("mov {}, fs:[0]", out(reg) base) };
        let ok = !base.is_null() && unsafe { base.add(16).cast::<*const u8>().read() } == base;
        return_if!(!ok, None);
        let id = sys::tid();
        let mut offsets = core::iter::once(0x2d0).chain((0x100..=0x600).step_by(4));
        offsets.find(|&i| unsafe { base.add(i).cast::<i32>().read() } == id)
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

// Private collector tables retain capacity between scans. Mapping failure
// skips the new item without losing live descriptors or existing samples.
// All-zero EMPTY keeps static Sampler in .bss NOBITS (zero .data bytes).
struct Table<T> {
    storage: Option<MappedRegion>,
    len: usize,
    capacity: usize,
    _marker: PhantomData<T>,
}
// Only push extends the initialized prefix. The private mapping stays
// exclusively owned by the table until the next growth or drop.
impl<T> core::ops::Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr(), self.len) }
    }
}
impl<T> Drop for Table<T> {
    fn drop(&mut self) {
        self.truncate(0);
    }
}
impl<T> Table<T> {
    const EMPTY: Self = Self {
        storage: None,
        len: 0,
        capacity: 0,
        _marker: PhantomData,
    };
    fn ptr(&self) -> *mut T {
        let Some(map) = &self.storage else {
            return ptr::dangling_mut();
        };
        map.as_ptr().cast()
    }
    fn items_mut(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }
    fn push(&mut self, value: T) -> Option<&mut T> {
        if self.len == self.capacity {
            let cap = self.len.checked_mul(2)?.max(64);
            let map = MappedRegion::writable(cap.checked_mul(size_of::<T>())?).ok()?;
            let ptr = map.as_ptr().cast::<T>();
            return_if!(!ptr.is_aligned(), None);
            // Move the initialized prefix before releasing the previous mapping.
            unsafe { self.ptr().copy_to_nonoverlapping(ptr, self.len) };
            (self.storage, self.capacity) = (Some(map), cap);
        }
        // The next slot is aligned and within capacity, but still uninitialized.
        unsafe { self.ptr().add(self.len).write(value) };
        self.len += 1;
        self.items_mut().last_mut()
    }
    fn insert<K: Eq>(&mut self, value: T, key: impl Fn(&T) -> K) -> Option<&mut T> {
        match self.iter().position(|item| key(item) == key(&value)) {
            Some(i) => self.items_mut().get_mut(i),
            None => self.push(value),
        }
    }
    fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let items = self.items_mut();
        let n = (0..items.len()).fold(0, |n, i| {
            return_if!(!keep(&items[i]), n);
            items.swap(i, n);
            n + 1
        });
        self.truncate(n);
    }
    fn truncate(&mut self, n: usize) {
        // The suffix holds exactly the removed entries, including owned fds.
        let removed = &raw mut self.items_mut()[n..];
        self.len = n;
        unsafe { removed.drop_in_place() };
    }
}

// perf_event_attr v3 through clockid. IP, TID, TIME, REGS_USER, STACK_USER.
fn open_event(tid: i32, [a, b, c, d, e, f]: [u64; 6]) -> Result<OwnedFd, i32> {
    let attr = [1 | (96 << 32), a, b, c, 0, d, 0, 0, 0, 0, e, f];
    let fd = unsafe { sys::perf_event_open(&attr, tid, -1, -1, 8) } as i32;
    unsafe { OwnedFd::from_raw(fd) }.ok_or(fd)
}

// A ring owns its mapping and fd together. Its data follows the metadata page.
struct Entry {
    task: Task,
    name: Comm,
    map: MappedRegion,
    _fd: OwnedFd,
    page: usize,
    size: usize,
    clock: bool,
}
impl Entry {
    fn open(mut task: Task, page: usize, mut pages: usize, stack: u32) -> Result<Self, i32> {
        task.rate = nonzero(task.rate, if task.freq { 20 } else { SECOND / 20 });
        let flags = (1 << 5) | (1 << 6) | ((task.freq as u64) << 10);
        let (config, rate) = (task.event.1 as u64, task.rate);
        let open = |clock: u64| {
            let (flags, size) = (flags | (clock << 25), stack as u64 | (clock << 32));
            open_event(task.tid, [config, rate, 7 | (3 << 12), flags, MASK, size])
        };
        let result = open(1);
        let clock = !matches!(result, Err(-22));
        let fd = if clock { result } else { open(0) }.map_err(|_| 0)?;
        // Header, IP, PID/TID, time, ABI, registers, stack size, data and dyn_size.
        // Leave one byte free so the ring can distinguish full from empty.
        let min = ((size_of::<[u64; REGS + 7]>() + stack as usize) / page + 1).next_power_of_two();
        let map = loop {
            let len = (pages + 1) * page;
            let mapped = unsafe { MappedRegion::try_map(0, len, 3, 1, fd.as_raw(), 0) };
            match mapped {
                Err(-1) if pages > min => pages /= 2,
                other => break other?,
            }
        };
        return_if!(page < 1040 || map.as_ptr().is_null(), Err(0));
        let (name, size) = (comm(task.pid, task.tid), pages * page);
        Ok(Self {
            task,
            name,
            map,
            _fd: fd,
            page,
            size,
            clock,
        })
    }
}

impl State {
    fn poll(&mut self, session: &Session, only_async: bool) -> usize {
        let count = drain_async(session);
        return_if!(only_async, count);
        let emit = |tls: &mut Tls, (task, regs, ktime_ns, stack): Frame, name: &Comm| {
            let Task { pid, tid, .. } = task;
            let mut data = registers(regs, if task.freq { 0 } else { task.rate });
            let sample = PerfSample {
                pid,
                tid,
                fsbase: tls.resolve(pid, tid),
                stack_rsp: regs[SP] as usize,
                stack_data: stack.first().map_or(ptr::null(), ptr::from_ref),
                stack_len: stack.len(),
                comm: comm_ptr(name),
                ktime_ns,
                ..PerfSample::default()
            };
            unsafe { exec_sample(task.event.0, 0, &sample, &mut data) };
        };
        self.drain(emit);
        let now = clock(1);
        return_if!(now.wrapping_sub(self.last) < 5_000_000, count);
        self.last = now;
        // The poller holds the runtime session for the entire handler scan.
        let link = |fd| {
            let (event, prog) = handler_fields(fd, 2, |h| (h.id, h.ty))?;
            enabled_event_target(event)?;
            let sw = unsafe { bpftime_perf_data(event).as_ref() }?;
            matches!(sw.config, 0 | 1).then_some(Task {
                event: (prog, sw.config),
                target: sw.target_pid.load(Acquire),
                rate: sw.sample_period_or_freq.load(Acquire),
                freq: sw.is_freq.load(Acquire),
                ..Task::default()
            })
        };
        let mut links = live_fds().filter_map(link).peekable();
        let empty = links.peek().is_none();
        let idle = self.entries.is_empty() && self.wall.is_empty();
        return_if!(empty && idle, count);
        if empty || self.reconciled == 0 || now.wrapping_sub(self.reconciled) >= SECOND / 2 {
            let mut specs = Table::EMPTY;
            for spec in links {
                specs.insert(spec, |s| (s.event, s.target));
            }
            self.reconcile(session, &specs, now);
        }
        return_if!(empty, count);
        self.drain(emit);
        self.sample_wall(emit);
        count
    }

    fn reconcile(&mut self, _session: &Session, specs: &[Task], now: u64) {
        let mut pids = Table::EMPTY;
        let mut registered = 0;
        if specs.iter().any(|s| s.target <= 0) {
            let (me, uid) = (sys::pid(), sys::euid());
            let slots = unsafe { pid_slots(false) }.unwrap_or_default();
            let clients = slots.iter().map(|s| s.load(Acquire));
            for pid in clients.filter(|&p| p > 0 && p != me) {
                pids.insert(pid, |&p| p);
            }
            registered = pids.len();
            ids(0, |pid| {
                return_if!(pid == me || !same_uid(pid, uid));
                pids.insert(pid, |&p| p);
            });
        }
        let (mut tasks, act) = (Table::EMPTY, &mut self.activity);
        let key = |t: &Task| (t.event, t.tid);
        let mut discover = |spec: Task, pid, tid| {
            let i = tasks.len();
            let t = tasks.push(Task { pid, tid, ..spec })?;
            let fresh = Activity {
                tid,
                ..Activity::default()
            };
            let a = act.insert(fresh, |a| a.tid)?;
            if a.generation != now {
                let n = ticks(read(pid, tid, c"stat", &mut [0; 512])).unwrap_or(a.ticks);
                let elapsed = n.saturating_sub(a.ticks);
                a.delta = if a.generation == 0 { n.min(1) } else { elapsed };
                a.idle = if a.delta == 0 { a.idle + 1 } else { 0 };
                (a.generation, a.ticks) = (now, n);
            }
            t.delta = a.delta;
            let prior = self.wall.iter().find(|w| key(w) == key(t));
            t.due = prior.map_or(0, |w| w.due);
            // Stable hot-first ordering without the generic sort's panic path.
            // Insert after equally hot tasks to preserve discovery order.
            let j = tasks[..i].partition_point(|x| x.delta >= a.delta);
            tasks.items_mut()[j..].rotate_right(1);
            Some(())
        };
        for &spec in specs {
            let target = core::slice::from_ref(&spec.target);
            for &pid in if spec.target > 0 { target } else { &pids[..] } {
                ids(pid, |tid| discover(spec, pid, tid));
            }
        }
        act.retain(|a| a.generation == now);
        let live = |pid| pids.contains(&pid) || specs.iter().any(|s| s.target == pid);
        let activity = |tid| act.iter().find(|a| a.tid == tid);
        let cache = &mut self.tls.cache;
        cache.retain(|&(p, t, _)| live(p) && activity(t).is_some());
        self.tls.scans.retain(|v| live(v.0));
        let filter = tasks.len() > 64;
        self.entries.retain(|e| {
            tasks.iter().any(|t| key(t) == key(&e.task))
                && !(filter && activity(e.task.tid).is_some_and(|a| a.idle >= 6))
        });
        self.wall.truncate(0);
        self.reconciled = if specs.is_empty() { 0 } else { now };
        return_if!(specs.is_empty(), (self.cursor, self.wall_cursor) = (0, 0));
        refresh_samples();
        let (page, stack) = (page(), stack_bytes());
        let min = (2 * (stack as usize + 4096)).div_ceil(page);
        let raw = bpftime_runtime::env(c"BPFTIME_PERF_RING_PAGES", |v| os::number(v?, 10));
        let want = nonzero(raw.unwrap_or(0), 65536usize.div_ceil(page) as u64);
        let pages = (want as usize).max(min).min(1024).next_power_of_two();
        let nofile = sys::nofile_limit().filter(|&n| n > 256);
        let max = nofile.map_or(256, |n| (n / 2).min(2048));
        tasks.iter().any(|&t| {
            return_if!(self.entries.len() >= max || (filter && t.delta == 0), true);
            return_if!(self.entries.iter().any(|e| key(&e.task) == key(&t)), false);
            let opened = Entry::open(t, page, pages, stack);
            matches!(opened.and_then(|e| self.entries.push(e).ok_or(-1)), Err(-1))
        });
        let eligible = |t: &&Task| t.target > 0 || pids[..registered].contains(&t.pid);
        let group = |main| tasks.iter().filter(move |t| (t.pid == t.tid) == main);
        for &t in group(true).chain(group(false)).filter(eligible).take(2048) {
            self.wall.push(t);
        }
    }

    fn drain(&mut self, emit: impl Fn(&mut Tls, Frame, &Comm)) {
        let n = self.entries.len();
        return_if!(n == 0);
        let start = self.cursor % n;
        self.cursor = (start + 1) % n;
        let (mut left, budget) = (256usize, (256 / n).max(4));
        let mut entries = self.entries.iter().cycle().skip(start).take(n);
        entries.any(|e| {
            // The collector owns the mapping. Only copy published bytes before releasing tail.
            // perf_event_mmap_page publishes data_head and data_tail at 1024.
            let base = e.map.as_ptr();
            let [published, consumed]: &[AtomicU64; 2] = unsafe { &*base.add(1024).cast() };
            let (head, mut tail) = (published.load(Acquire), consumed.load(Relaxed));
            return_if!(tail >= head, false);
            let read = |at: u64, out: &mut [u8]| {
                return_if!(out.len() > e.size || out.len() as u64 > head.saturating_sub(at));
                let pos = at as usize & (e.size - 1);
                let (a, b) = out.split_at_mut(out.len().min(e.size - pos));
                // Copy only published ranges. The producer owns the rest.
                let ring = base.wrapping_add(e.page);
                unsafe { core::ptr::copy_nonoverlapping(ring.add(pos), a.as_mut_ptr(), a.len()) };
                unsafe { core::ptr::copy_nonoverlapping(ring, b.as_mut_ptr(), b.len()) };
            };
            let remaining = left.saturating_sub(budget);
            while tail < head && left > remaining {
                let mut header = [0; 8];
                read(tail, &mut header);
                let len = u16::from_ne_bytes([header[6], header[7]]) as usize;
                if len < 8 || len > e.size || len as u64 > head - tail {
                    tail = head;
                    break;
                }
                if u32::from_ne_bytes([header[0], header[1], header[2], header[3]]) == 9 {
                    let rec = &mut self.scratch[..len];
                    read(tail, rec);
                    if let Some(frame) = sample(e.task, e.clock, rec) {
                        emit(&mut self.tls, frame, &e.name);
                    }
                    left -= 1;
                }
                tail += len as u64;
            }
            consumed.store(tail, Release);
            left == 0
        });
    }

    fn sample_wall(&mut self, emit: impl Fn(&mut Tls, Frame, &Comm)) {
        let now = clock(1);
        return_if!(self.wall.is_empty() || now == 0);
        let stack = &mut self.scratch[..stack_bytes().min(8192) as usize];
        let main = self.wall.partition_point(|t| t.pid == t.tid);
        let (leaders, workers) = self.wall.items_mut().split_at_mut(main);
        let floor = workers.len() as u64 * (SECOND / 500);
        let due = |t: &&mut Task| t.due <= now;
        let cursor = &mut self.wall_cursor;
        *cursor %= workers.len().max(1);
        let (before, after) = workers.split_at_mut(*cursor);
        let background = after.iter_mut().chain(before).inspect(|_| *cursor += 1);
        let leaders = leaders.iter_mut().filter(due);
        for t in leaders.chain(background.filter(due).take(16)).take(256) {
            let min = if t.pid == t.tid { 0 } else { floor };
            let rate = nonzero(t.rate, if t.freq { 20 } else { SECOND / 20 });
            let period = if t.freq { SECOND / rate } else { rate };
            t.due = now.wrapping_add(period.max(min).max(1_000_000));
            if let Some(frame) = wall(*t, now, stack, &mut self.exec_maps) {
                emit(&mut self.tls, frame, &comm(t.pid, t.tid));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn strip_pac(mut ip: u64) -> u64 {
    // XPACLRI uses the CPU's instruction address mask. It is a NOP on
    // pre-PAC CPUs. It needs no signing key and leaves the snapshot intact.
    unsafe { core::arch::asm!("xpaclri", inout("x30") ip, options(nostack, nomem)) };
    ip
}

#[cfg(target_arch = "aarch64")]
#[test]
fn wall_sample_preserves_cancel_frames() {
    // Debian glibc 2.41 text offsets and BL encodings. The internal
    // wrapper has a 32-byte frame and the outer wrapper a 16-byte frame.
    let (sp, pc) = (0x7fff_0000u64, 0x8f2ac);
    let sign = |mut ip: u64| {
        unsafe { core::arch::asm!("paciasp", inout("x30") ip, options(nostack, nomem)) };
        ip
    };
    let stack = [sp + 32, sign(0x8297c), 0, 0, sp + 64, sign(0x40300c)].map(u64::to_ne_bytes);
    let read = |addr, buf: &mut [u8]| {
        match addr {
            0x8f2a4 => buf.copy_from_slice(&0xd4000001_aa0703e5u64.to_le_bytes()),
            0x82954 => buf.copy_from_slice(&0xd4000001_97ffffcbu64.to_le_bytes()),
            0x82978 => buf.copy_from_slice(&0x97ffffdau32.to_le_bytes()),
            0x828e0 => buf[84..88].copy_from_slice(&0x94003253u32.to_le_bytes()),
            _ => return false,
        }
        true
    };
    let sample = |pc| {
        unwind::registers(
            unwind::wall_registers(sp, pc, stack.as_flattened(), read),
            17,
        )
    };
    let regs = sample(pc);
    assert_eq!(&regs[29..33], &[sp, 0x82938, sp, pc]);
    // The leaf keeps SP, then CFA=sp+32 restores FP and LR at CFA-32/-24.
    let cfa = regs[31] + 32;
    let load = |addr| u64::from_ne_bytes(stack[((addr - sp) / 8) as usize]);
    assert_eq!((load(cfa - 32), strip_pac(load(cfa - 24))), (cfa, 0x8297c));
    assert_eq!(strip_pac(load(cfa + 8)), 0x40300c);
    // Inline svc in the same non-leaf uses its own FDE and no live LR.
    assert_eq!(&sample(0x8295c)[29..33], &[sp, 0, sp, 0x8295c]);
}

#[cfg(all(test, feature = "native-tests"))]
const PERF_SIZES: (&str, &str) = ("BPFTIME_PERF_STACK_BYTES", "BPFTIME_PERF_RING_PAGES");

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/software_test.rs"]
mod software;
