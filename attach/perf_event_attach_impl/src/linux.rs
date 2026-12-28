// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux software perf-event sampler, collector tables, and ring draining.
//! Pure-safe scheduling/reconciliation and `/proc`/TLS/unwind helpers live in
//! `#![forbid(unsafe_code)]` submodules.

use bpftime_runtime::sys::abi::{MAP_SHARED, PROT_READ, PROT_WRITE};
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

fn nonzero<T: From<u8> + Eq>(value: T, default: T) -> T {
    return_if!(value == 0.into(), default);
    value
}

fn run_sample<T>(fd: i32, ticket: u64, mut sample: PerfSample, comm: &Comm, data: &mut [T]) {
    if comm[0] != 0 {
        sample.comm = comm.as_ptr();
    }
    unsafe { exec_sample(fd, ticket, &sample, data) };
}

fn drain_async() -> usize {
    let raw_ring = bpftime_async_ring();
    let tls = some_or_return!(ptr::NonNull::new(helper_tls()), 0).as_ptr();
    let ring = some_or_return!(unsafe { raw_ring.as_ref() }, 0);
    let mut drained = 0;
    // Until we hold the lease a producer may still be writing the payload.
    let take = |slot_idx| {
        let slot_ptr = ptr::NonNull::new(ring_slot(raw_ring, slot_idx))?.as_ptr();
        let (lock, ready) = unsafe { (&(*slot_ptr).lock, &(*slot_ptr).frame.ready) };
        let guard = lock.take_if(|| ready.load(Acquire) != 0)?;
        Some((slot_idx, unsafe { &(*slot_ptr).frame }, guard))
    };
    for (slot_idx, frame, _guard) in (0..ring.capacity as i32).filter_map(take) {
        if frame.executing.swap(1, Relaxed) != 0 {
            ring.dead_skipped.fetch_add(1, Relaxed);
        } else {
            let ctx_len = frame.ctx_len as usize;
            if frame.target_ticket != 0 && ctx_len > 0 && ctx_len <= frame.ctx_buf.len() {
                let mut data = frame.ctx_buf;
                let vcpu = ring.real_ncpu as i32 + slot_idx;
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
                let prev = unsafe { (&raw mut (*tls).depth).replace(frame.tail_call_depth.into()) };
                let (prog_fd, ticket) = (frame.target_prog_fd, frame.target_ticket);
                run_sample(prog_fd, ticket, sample, &frame.comm, &mut data[..ctx_len]);
                unsafe { (&raw mut (*tls).depth).write(prev) };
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

// TLS fsbase cache and per-PID scan backoff. The 128 KiB remote-read window
// and BFS scratch tables are mapped transiently only on a cache miss.
struct Tls(Table<(i32, i32, u64)>, Table<(i32, u64)>);

// Static scratch holds one perf sample or wall stack; TLS scans allocate
// their 128 KiB read window transiently so static Sampler stays at ~64 KiB .bss.
struct State {
    activity: Table<Activity>,
    entries: Table<Entry>,
    wall: Table<Task>,
    tls: Tls,
    scratch: [u8; 65536],
    times: [u64; 2],     // [last_poll, last_reconcile]
    cursors: [usize; 2], // [entries, wall]
}

// The collector starts with empty tables, counters and scratch space.
// The existing busy flag gives one poller exclusive access to the collector.
pub struct Sampler(AtomicBool, Bss<State>);
impl Sampler {
    pub const fn empty() -> Self {
        let state = State {
            activity: Table::EMPTY,
            entries: Table::EMPTY,
            wall: Table::EMPTY,
            tls: Tls(Table::EMPTY, Table::EMPTY),
            scratch: [0; 65536],
            times: [0; 2],
            cursors: [0; 2],
        };
        Self(AtomicBool::new(false), Bss::new(state))
    }

    // A busy collector still owns its session. The owner retries on return.
    pub fn finish(&'static self) {
        return_if!(self.0.swap(true, AcqRel));
        release_samples();
        // No further access is possible once busy stays set.
        unsafe { self.1 .0.get().drop_in_place() };
    }

    #[cfg(all(test, feature = "native-tests"))]
    fn with<T: Default>(&self, func: impl FnOnce(&mut State) -> T) -> T {
        try_with(&self.0, || func(unsafe { &mut *self.1 .0.get() }))
    }

    // Check admission inside the same guard that excludes finish.
    pub fn poll_if(&self, only_async: bool, active: impl FnOnce() -> bool) -> usize {
        // Only the thread that acquired busy may borrow the state.
        try_with(&self.0, || {
            unsafe { &mut *self.1 .0.get() }.poll(only_async, active)
        })
    }
}

pub mod os {
    pub use super::unwind::{ids, proc_file, read, same_uid};
    pub use bpftime_runtime::{linux::vm_read as copy, maps::number};
}

// glibc tcbhead_t has two self pointers. Verify the tid offset on
// this thread and validate every candidate against the target task list.
fn tid_offset() -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        let base = sys::tp() as *const u8;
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
struct Table<T>(Option<MappedRegion>, usize, usize, PhantomData<T>);
// Only push extends the initialized prefix. The private mapping stays
// exclusively owned by the table until the next growth or drop.
impl<T> core::ops::Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr(), self.1) }
    }
}
impl<T> Drop for Table<T> {
    fn drop(&mut self) {
        self.truncate(0);
    }
}
impl<T> Table<T> {
    const EMPTY: Self = Self(None, 0, 0, PhantomData);
    fn ptr(&self) -> *mut T {
        self.0
            .as_ref()
            .map_or(ptr::dangling_mut(), |reg| reg.as_ptr().cast())
    }
    fn items_mut(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr(), self.1) }
    }
    fn push(&mut self, value: T) -> Option<&mut T> {
        if self.1 == self.2 {
            let cap = self.1.checked_mul(2)?.max(64);
            let map = MappedRegion::writable(cap.checked_mul(size_of::<T>())?).ok()?;
            let dst = map.as_ptr().cast::<T>();
            return_if!(!dst.is_aligned(), None);
            // Move the initialized prefix before releasing the previous mapping.
            unsafe { self.ptr().copy_to_nonoverlapping(dst, self.1) };
            (self.0, self.2) = (Some(map), cap);
        }
        // The next slot is aligned and within capacity, but still uninitialized.
        unsafe { self.ptr().add(self.1).write(value) };
        self.1 += 1;
        self.items_mut().last_mut()
    }
    fn insert<K: Eq>(&mut self, value: T, key: impl Fn(&T) -> K) -> Option<&mut T> {
        match self.iter().position(|item| key(item) == key(&value)) {
            Some(i) => self.items_mut().get_mut(i),
            None => self.push(value),
        }
    }
    fn retain(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        let items = self.items_mut();
        let n = (0..items.len()).fold(0, |n, i| {
            return_if!(!keep(&mut items[i]), n);
            items.swap(i, n);
            n + 1
        });
        self.truncate(n);
    }
    fn truncate(&mut self, n: usize) {
        // The suffix holds exactly the removed entries, including owned fds.
        let removed = &raw mut self.items_mut()[n..];
        self.1 = n;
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
    size: usize,
    clock: bool,
}
fn open_entry(mut task: Task, page: usize, mut pages: usize, stack: u32) -> Result<Entry, i32> {
    task.rate = nonzero(task.rate, if task.freq { 20 } else { SECOND / 20 });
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
    let prot = PROT_READ | PROT_WRITE;
    let map = loop {
        match unsafe {
            MappedRegion::try_map(0, (pages + 1) * page, prot, MAP_SHARED, _fd.as_raw(), 0)
        } {
            Err(-1) if pages > min => pages /= 2,
            other => break other?,
        }
    };
    return_if!(page < 1040 || map.as_ptr().is_null(), Err(0));
    Ok(Entry {
        name: comm(task.pid, task.tid),
        task,
        map,
        _fd,
        size: pages * page,
        clock,
    })
}

fn emit(tls: &mut Tls, (task, regs, ktime_ns, stack): Frame, name: &Comm) {
    let (task_flags, nr_threads) = task.meta;
    let mut data = registers(regs, if task.freq { 0 } else { task.rate });
    let sample = PerfSample {
        pid: task.pid,
        tid: task.tid,
        fsbase: tls.resolve(task.pid, task.tid),
        stack_rsp: regs[SP] as usize,
        stack_data: stack.first().map_or(ptr::null(), ptr::from_ref),
        stack_len: stack.len(),
        ktime_ns,
        task_flags,
        nr_threads,
        ..PerfSample::default()
    };
    run_sample(task.event.0, 0, sample, name, &mut data);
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
        if empty || self.times[1] == 0 || now.wrapping_sub(self.times[1]) >= SECOND / 2 {
            let mut specs = Table::EMPTY;
            links.for_each(|s| _ = specs.insert(s, |x| (x.event, x.target)));
            if with_pid_slots(false, |slots| self.reconcile(&specs, slots, now)).is_none() {
                self.reconcile(&specs, &[], now);
            }
        }
        return_if!(empty, count);
        self.drain();
        self.sample_wall();
        count
    }

    fn drain(&mut self) {
        let n = self.entries.len();
        return_if!(n == 0);
        let start = self.cursors[0] % n;
        self.cursors[0] = (start + 1) % n;
        let page = sys::getpagesize().max(1) as usize;
        let (mut left, budget) = (256usize, (256 / n).max(4));
        self.entries.iter().cycle().skip(start).take(n).any(|e| {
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
                let ring = base.wrapping_add(page);
                for (src, dst) in [(ring.wrapping_add(pos), a), (ring, b)] {
                    unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
                }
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
fn page() -> usize {
    sys::getpagesize().max(1) as usize
}

#[cfg(all(test, feature = "native-tests"))]
const PERF_SIZES: (&str, &str) = ("BPFTIME_PERF_STACK_BYTES", "BPFTIME_PERF_RING_PAGES");

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/software_test.rs"]
mod software;
