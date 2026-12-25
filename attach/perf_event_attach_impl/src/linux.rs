// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
pub use bpftime_attach_common::{linux, sys, sys::raw};
use core::ffi::{c_char, CStr};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use core::{cell::UnsafeCell, ptr::null};
use linux::{MappedRegion, OwnedFd};
use os::*;

const SECOND: u64 = 1_000_000_000;
type Comm = [c_char; 16];
use bpftime_runtime::*;
unsafe extern "C" {
    safe fn getpagesize() -> i32;
}
fn page() -> usize {
    getpagesize().max(1) as usize
}
fn nonzero<T: From<u8> + Eq>(value: T, default: T) -> T {
    return_if!(value == 0.into(), default);
    value
}
fn env(name: &CStr, default: u64) -> u64 {
    let value = bpftime_runtime::env(name, |v| number(v?, 10));
    nonzero(value.unwrap_or(0), default)
}
fn stack_bytes() -> u32 {
    env(c"BPFTIME_PERF_STACK_BYTES", 32768).clamp(1024, 65528) as u32 & !7
}
fn ring_pages(stack: u32, page: usize) -> usize {
    let min = (2 * (stack as usize + 4096)).div_ceil(page);
    let pages = env(c"BPFTIME_PERF_RING_PAGES", 65536usize.div_ceil(page) as u64);
    (pages as usize).max(min).min(1024).next_power_of_two()
}
fn comm_ptr(name: &Comm) -> bpftime_attach_common::Str {
    return_if!(name[0] == 0, null());
    name.as_ptr()
}
unsafe fn drain_async() -> usize {
    let raw_ring = bpftime_async_ring();
    let tls = some_or_return!(core::ptr::NonNull::new(helper_tls()), 0);
    let (ring, depth) = unsafe {
        (
            some_or_return!(raw_ring.as_ref(), 0),
            &raw mut (*tls.as_ptr()).depth,
        )
    };
    let mut drained = 0;
    for i in 0..ring.capacity as i32 {
        // Until we hold the lease a producer may still be writing the payload.
        let Some(slot) = core::ptr::NonNull::new(ring_slot(raw_ring, i)) else {
            continue;
        };
        let (s, _guard) = unsafe {
            let slot = slot.as_ref();
            let Some(guard) = slot.lock.take_if(|| slot.frame.ready.load(Acquire) != 0) else {
                continue;
            };
            (&slot.frame, guard)
        };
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
                unsafe {
                    let prev = depth.replace(s.tail_call_depth.into());
                    exec_sample(s.target_prog_fd, s.target_ticket, &sample, &mut data[..n]);
                    depth.write(prev);
                }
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

struct State {
    specs: Table<Task>,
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
impl State {
    const fn new() -> Self {
        Self {
            specs: Table::new(),
            processes: Table::new(),
            tasks: Table::new(),
            activity: Table::new(),
            entries: Table::new(),
            wall: Table::new(),
            tls: Tls::new(),
            scratch: [0; 65536],
            last: 0,
            reconciled: 0,
            cursor: 0,
            wall_cursor: 0,
        }
    }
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
            state: UnsafeCell::new(State::new()),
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
    /// # Safety
    /// Keep the runtime session live during dispatch and until finish succeeds.
    pub unsafe fn poll_if(&self, only_async: bool, active: impl FnOnce() -> bool) -> usize {
        self.with(|v| {
            // Check admission inside the same guard that excludes finish.
            return_if!(!active(), 0);
            let count = unsafe { drain_async() };
            return_if!(only_async, count);
            let emit = |tls: &mut Tls, (task, regs, ktime_ns, stack): Frame, name: &Comm| {
                let Task { pid, tid, .. } = task;
                let mut data = registers(regs, if task.freq { 0 } else { task.rate });
                let sample = PerfSample {
                    pid,
                    tid,
                    fsbase: tls.resolve(pid, tid),
                    stack_rsp: regs[SP] as usize,
                    stack_data: stack.first().map_or(null(), core::ptr::from_ref),
                    stack_len: stack.len(),
                    comm: comm_ptr(name),
                    ktime_ns,
                    ..PerfSample::default()
                };
                unsafe { exec_sample(task.event.0, 0, &sample, &mut data) };
            };
            v.drain(emit);
            let now = clock(1);
            return_if!(now.wrapping_sub(v.last) < 5_000_000, count);
            v.last = now;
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
            return_if!(empty && v.entries.is_empty() && v.wall.is_empty(), count);
            if empty || v.reconciled == 0 || now.wrapping_sub(v.reconciled) >= SECOND / 2 {
                v.specs.truncate(0);
                for spec in links {
                    v.specs.insert(spec, |s| (s.event, s.target));
                }
                v.reconcile(now);
            }
            return_if!(empty, count);
            v.drain(emit);
            v.sample_wall(emit);
            count
        })
    }
}

#[test]
fn comm_and_cpu_ticks() {
    let line = b"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0";
    assert_eq!(ticks(line), Some(579));
    assert_eq!(ticks(b"broken_stat_line"), None);
}
#[cfg(all(test, feature = "native-tests"))]
const PERF_SIZES: (&str, &str) = ("BPFTIME_PERF_STACK_BYTES", "BPFTIME_PERF_RING_PAGES");

pub mod os {
    use super::*;
    use core::ptr::NonNull;

    // Private collector tables retain capacity between scans. Mapping failure
    // skips the new item without losing live descriptors or existing samples.
    pub(super) struct Table<T> {
        _storage: Option<MappedRegion>,
        len: usize,
        capacity: usize,
        data: NonNull<T>,
    }
    impl<T> Table<T> {
        pub(super) const fn new() -> Self {
            Self {
                _storage: None,
                len: 0,
                capacity: 0,
                data: NonNull::dangling(),
            }
        }
    }
    // Only push extends the initialized prefix. The private mapping stays
    // exclusively owned by the table until the next growth or drop.
    impl<T> core::ops::Deref for Table<T> {
        type Target = [T];
        fn deref(&self) -> &[T] {
            unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.len) }
        }
    }
    impl<T> Drop for Table<T> {
        fn drop(&mut self) {
            self.truncate(0);
        }
    }
    impl<T> Table<T> {
        pub fn items_mut(&mut self) -> &mut [T] {
            unsafe { core::slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
        }
        pub fn push(&mut self, value: T) -> Option<&mut T> {
            if self.len == self.capacity {
                let cap = self.len.checked_mul(2)?.max(64);
                let layout = core::alloc::Layout::array::<T>(cap).ok()?;
                let map = MappedRegion::writable(layout.size()).ok()?;
                let ptr = NonNull::new(map.as_ptr().cast::<T>())?;
                return_if!(!ptr.is_aligned(), None);
                // Move the initialized prefix before releasing the previous mapping.
                unsafe { self.data.copy_to_nonoverlapping(ptr, self.len) };
                (self.data, self.capacity, self._storage) = (ptr, cap, Some(map));
            }
            // The next slot is aligned and within capacity, but still uninitialized.
            unsafe { self.data.add(self.len).write(value) };
            self.len += 1;
            self.items_mut().last_mut()
        }
        pub fn insert<K: Eq>(&mut self, value: T, key: impl Fn(&T) -> K) -> Option<&mut T> {
            let wanted = key(&value);
            match self.iter().position(|item| key(item) == wanted) {
                Some(i) => self.items_mut().get_mut(i),
                None => self.push(value),
            }
        }
        pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
            let items = self.items_mut();
            let n = (0..items.len()).fold(0, |n, i| {
                return_if!(!keep(&items[i]), n);
                items.swap(i, n);
                n + 1
            });
            self.truncate(n);
        }
        pub fn truncate(&mut self, n: usize) {
            // The suffix holds exactly the removed entries, including owned fds.
            let removed = &raw mut self.items_mut()[n..];
            self.len = n;
            unsafe { removed.drop_in_place() };
        }
    }

    pub use bpftime_attach_common::number;

    pub(super) fn ticks(s: &[u8]) -> Option<u64> {
        let rest = s.get(s.iter().rposition(|&b| b == b')')? + 1..)?;
        let mut fields = rest.split(|&b| b == b' ').filter(|v| !v.is_empty());
        Some(number(fields.nth(11)?, 10)?.wrapping_add(number(fields.next()?, 10)?))
    }

    fn path<'a>(pid: i32, tid: i32, file: &CStr, buf: &'a mut [u8; 64]) -> Option<&'a CStr> {
        use core::fmt::NumBuffer;
        let (mut p, mut t) = (NumBuffer::new(), NumBuffer::new());
        let pid = pid.format_into(&mut p).as_bytes();
        let task = (tid > 0).then(|| [b"/task/".as_slice(), tid.format_into(&mut t).as_bytes()]);
        let (mut out, [dir, tid]) = (buf.as_mut_slice(), task.unwrap_or_default());
        for part in [b"/proc/", pid, dir, tid, b"/", file.to_bytes_with_nul()] {
            out.split_off_mut(..part.len())?.copy_from_slice(part);
        }
        CStr::from_bytes_until_nul(buf).ok()
    }
    pub fn proc_file(pid: i32, tid: i32, file: &CStr) -> Option<OwnedFd> {
        return_if!(pid == 0, OwnedFd::open(c"/proc", 0));
        OwnedFd::open(path(pid, tid, file, &mut [0; 64])?, 0)
    }
    pub fn read<'a>(pid: i32, tid: i32, file: &CStr, buf: &'a mut [u8]) -> &'a [u8] {
        let n = proc_file(pid, tid, file).map_or(0, |f| f.read(buf));
        buf.get(..n).unwrap_or_default()
    }
    pub(super) fn comm(pid: i32, tid: i32) -> [c_char; 16] {
        let mut buf = [0; 16];
        let name = read(pid, tid, c"comm", &mut buf[..15]);
        let len = name.strip_suffix(b"\n").unwrap_or(name).len();
        buf[len] = 0;
        buf.map(|b| b as c_char)
    }
    pub fn ids<R>(pid: i32, mut visit: impl FnMut(i32) -> R) {
        let dir = some_or_return!(proc_file(pid, 0, c"task"));
        dir.entries(|name| {
            let id = some_or_return!(number(name.to_bytes(), 10).filter(|&id| id > 0));
            visit(id as i32);
        });
    }
    pub fn same_uid(pid: i32, uid: u32) -> bool {
        let shift = if cfg!(target_arch = "x86_64") { 32 } else { 0 };
        let st = path(pid, 0, c"", &mut [0; 64]).and_then(|p| linux::stat(-100, p));
        st.is_some_and(|s| (s[3] >> shift) as u32 == uid)
    }
    pub use sys::vm_read as copy;

    // glibc tcbhead_t has two self pointers. Verify the tid offset on
    // this thread and validate every candidate against the target task list.
    pub(super) fn tid_offset() -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let base: *const u8;
            core::arch::asm!("mov {}, fs:[0]",out(reg)base);
            if !base.is_null() && base.add(16).cast::<*const u8>().read() == base {
                let id = bpftime_attach_common::sys::tid();
                let mut offsets = core::iter::once(0x2d0).chain((0x100..=0x600).step_by(4));
                return offsets.find(|&i| base.add(i).cast::<i32>().read() == id);
            }
        }
        None
    }
}

fn region(start: u64, end: u64, perms: [u8; 4], line: &[u8]) -> Option<(u64, usize)> {
    let size = end.checked_sub(start)?;
    let private = matches!(perms, [b'r', b'w', _, b'p']);
    let special = |s: &[u8]| matches!(s, b"[heap]" | b"[stack]" | b"[vvar]" | b"[vdso]");
    let line = line.strip_suffix(b"\n")?;
    return_if!(!private || size < 4096 || line.contains(&b'/'), None);
    return_if!(line.split(u8::is_ascii_whitespace).any(special), None);
    let n = if size > 131072 { 65536 } else { size };
    Some((end - n, n as usize))
}
struct Tls {
    cache: Table<(i32, i32, u64)>,
    scans: Table<(i32, u64)>,
    tids: Table<i32>,
    queue: Table<u64>,
    buf: [u8; 131072],
}
impl Tls {
    const fn new() -> Self {
        Self {
            cache: Table::new(),
            scans: Table::new(),
            tids: Table::new(),
            queue: Table::new(),
            buf: [0; 131072],
        }
    }
    pub(crate) fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        return_if!(pid <= 0 || tid <= 0, 0);
        let key = |v: &&(i32, i32, u64)| (v.0, v.1) == (pid, tid);
        if let Some(v) = self.cache.iter().find(key) {
            return v.2;
        }
        let now = clock(1);
        return_if!(self.scans.iter().any(|&(p, t)| p == pid && now < t), 0);
        self.queue.truncate(0);
        self.tids.truncate(0);
        self.scan(pid);
        let delay = if self.queue.is_empty() { 30 } else { 1 };
        let found = self.cache.iter().find(key).map_or(0, |v| v.2);
        some_or_return!(self.scans.insert((pid, 0), |v| v.0), found).1 = now + delay * SECOND;
        found
    }
    fn scan(&mut self, pid: i32) -> Option<()> {
        let off = tid_offset()?;
        ids(pid, |t| self.tids.push(t).is_some());
        let mut record = |queue: &mut Table<u64>, addr: u64, tcb: &[u8]| {
            let bytes = addr.to_ne_bytes();
            return_if!(!tcb.starts_with(&bytes) || tcb.get(16..24)? != bytes, None);
            let tid = i32::from_ne_bytes(*tcb.get(off..)?.first_chunk()?);
            return_if!(!self.tids.contains(&tid) || queue.contains(&addr), None);
            queue.push(addr);
            self.cache.insert((pid, tid, addr), |v| (v.0, v.1))?.2 = addr;
            Some(())
        };
        let file = proc_file(pid, 0, c"maps")?;
        let fill = |buf: &mut [u8]| file.read(buf);
        bpftime_attach_common::maps::headers::<8192>(fill, |lo, hi, perms, line| {
            let (addr, len) = some_or_return!(region(lo, hi, perms, line), false);
            return_if!(!copy(pid, addr, &mut self.buf[..len]), false);
            for i in (0..len).step_by(16) {
                record(&mut self.queue, addr + i as u64, &self.buf[i..len]);
            }
            false
        });
        let list = off as u64 - 16;
        let (mut hops, mut i) = (0, 0);
        while let Some(&addr) = self.queue.get(i).filter(|_| hops < 4096) {
            i += 1;
            let mut links = [[0; 8]; 2];
            let follow = |link: u64| {
                let next = link.wrapping_sub(list);
                return_if!(link <= list || link & 7 != 0 || self.queue.contains(&next));
                hops += 1;
                let tcb = &mut self.buf[..off + 4];
                return_if!(!copy(pid, next, tcb));
                record(&mut self.queue, next, tcb);
            };
            if copy(pid, addr.wrapping_add(list), links.as_flattened_mut()) {
                links.map(u64::from_ne_bytes).into_iter().for_each(follow);
            }
        }
        Some(())
    }
}

#[test]
fn named_thread_mapping() {
    let line = b"1000-3000 rw-p 00000000 00:00 0 [anon:worker]\n";
    let (vma, _) = bpftime_attach_common::maps::parse(line).unwrap();
    assert_eq!(region(vma.lo, vma.hi, vma.perms, line), Some((4096, 8192)));
}

impl State {
    fn reconcile(&mut self, now: u64) {
        let (specs, pids) = (&self.specs, &mut self.processes);
        pids.truncate(0);
        let mut registered = 0;
        if specs.iter().any(|s| s.target <= 0) {
            let me = sys::pid();
            let slots = unsafe { pid_slots(false) }.unwrap_or_default();
            let clients = slots.iter().map(|s| s.load(Acquire));
            for pid in clients.filter(|&p| p > 0 && p != me) {
                pids.insert(pid, |&p| p);
            }
            registered = pids.len();
            let uid = sys::euid();
            ids(0, |pid| {
                return_if!(pid == me || !same_uid(pid, uid));
                pids.insert(pid, |&p| p);
            });
        }
        let (tasks, act) = (&mut self.tasks, &mut self.activity);
        tasks.truncate(0);
        let key = |t: &Task| (t.event, t.tid);
        let mut discover = |spec: Task, pid, tid| {
            let i = tasks.len();
            let t = tasks.push(Task { pid, tid, ..spec })?;
            let fresh = Activity {
                tid,
                ..Default::default()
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
        for &spec in specs.iter() {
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
        let pages = ring_pages(stack, page);
        let max = sys::nofile_limit()
            .filter(|&n| n > 256)
            .map_or(256, |n| (n / 2).min(2048));
        let entries = &mut self.entries;
        let attach = |&t: &Task| {
            return_if!(entries.len() >= max || (filter && t.delta == 0), true);
            return_if!(entries.iter().any(|e| key(&e.task) == key(&t)), false);
            let opened = Entry::open(t, page, pages, stack);
            matches!(opened.and_then(|e| entries.push(e).ok_or(-1)), Err(-1))
        };
        tasks.iter().any(attach);
        let eligible = |t: &&Task| t.target > 0 || pids[..registered].contains(&t.pid);
        let group = |main| tasks.iter().filter(move |t| (t.pid == t.tid) == main);
        for &t in group(true).chain(group(false)).filter(eligible).take(2048) {
            self.wall.push(t);
        }
    }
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
// perf_event_attr v3 through clockid. IP, TID, TIME, REGS_USER, STACK_USER.
fn open_event(tid: i32, fields: [u64; 6]) -> Result<OwnedFd, i32> {
    let [config, rate, sample, flags, mask, size] = fields;
    let kind = 1 | (96 << 32);
    let attr = [kind, config, rate, sample, 0, flags, 0, 0, 0, 0, mask, size];
    let fd = unsafe { sys::perf_event_open(&attr, tid, -1, -1, 8) } as i32;
    unsafe { OwnedFd::from_raw(fd) }.ok_or(fd)
}
const X86: bool = cfg!(target_arch = "x86_64");
const MASK: u64 = if X86 { 0xff0fff } else { (1 << 33) - 1 };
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
        let min = min_ring_pages(stack, page);
        let base = loop {
            let len = (pages + 1) * page;
            match unsafe { MappedRegion::try_map(0, len, 3, 1, fd.as_raw(), 0) } {
                Err(-1) if pages > min => pages /= 2,
                other => break other?,
            }
        };
        return_if!(base.as_ptr().is_null(), Err(0));
        Ok(Self {
            task,
            name: comm(task.pid, task.tid),
            map: base,
            _fd: fd,
            page,
            size: pages * page,
            clock,
        })
    }
    fn sample(mut task: Task, clock: bool, mut rest: &[u8]) -> Option<Frame<'_>> {
        let [_, ip, ids, time, abi] = words(&mut rest)?;
        task.pid = nonzero(ids as i32, task.pid);
        task.tid = nonzero((ids >> 32) as i32, task.tid);
        let zero = [0; REGS];
        let mut regs = if abi == 0 { zero } else { words(&mut rest)? };
        regs[PC] = nonzero(regs[PC], ip);
        let mut stack = || {
            let [len] = words(&mut rest)?;
            let data = rest.split_off(..len as usize)?;
            data.get(..len.min(words::<1>(&mut rest)?[0]) as usize)
        };
        let time = if clock { time } else { 0 };
        Some((task, regs, time, stack().unwrap_or_default()))
    }
}

const REGS: usize = MASK.count_ones() as usize;
fn min_ring_pages(stack: u32, page: usize) -> usize {
    // Header, IP, PID/TID, time, ABI, registers, stack size, data and dyn_size.
    let record = size_of::<[u64; REGS + 7]>() + stack as usize;
    // Leave one byte free so the ring can distinguish full from empty.
    (record / page + 1).next_power_of_two()
}
const SP: usize = if X86 { 7 } else { 31 };
const PC: usize = SP + 1;
fn words<const N: usize>(bytes: &mut &[u8]) -> Option<[u64; N]> {
    let head = bytes.split_off(..N * 8)?;
    Some(head.as_chunks().0.first_chunk()?.map(u64::from_ne_bytes))
}

type Regs = [u64; REGS];
type Frame<'a> = (Task, Regs, u64, &'a [u8]);
fn registers(r: Regs, period: u64) -> [u64; REGS + 3] {
    // perf register order -> bpf_perf_event_data (pt_regs, period, addr).
    #[cfg(target_arch = "x86_64")]
    {
        let [ax, bx, cx, dx, si, di, bp, sp, ip, flags, cs, ss, r8, r9, r10, r11, r12, r13, r14, r15] =
            r;
        let (cs, ss) = (nonzero(cs, 0x33), nonzero(ss, 0x2b));
        [
            r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, cs, flags, sp,
            ss, period, 0,
        ]
    }
    #[cfg(target_arch = "aarch64")]
    {
        let mut out = [0; 36];
        out[..REGS].copy_from_slice(&r);
        out[34] = period;
        out
    }
}

// A saved LR belongs to the frame at SP. Decode its incoming BL and
// look for the direct BL to the sampled glibc leaf in that function.
// Only the address following this second BL can be the leaf's live LR.
#[cfg(target_arch = "aarch64")]
fn leaf_lr(pc: u64, saved: u64, read: impl Fn(u64, &mut [u8]) -> bool) -> Option<u64> {
    fn branch(at: u64, insn: u32) -> Option<u64> {
        return_if!(insn >> 26 != 0b100101, None);
        at.checked_add_signed(((insn << 6) as i32 >> 4) as i64)
    }

    // __syscall_cancel_arch ends its argument shuffle with mov x5,x7,
    // syscall with mov x6,x7. PC is just past svc #0, 40 or 36 bytes
    // from entry, plus 4 for an optional leading BTI c.
    let mut end = [0; 8];
    return_if!(!read(pc.checked_sub(8)?, &mut end), None);
    let size = match u64::from_le_bytes(end) {
        0xd4000001_aa0703e5 => 40,
        0xd4000001_aa0703e6 => 36,
        _ => return None,
    };
    let (incoming, mut call) = (saved.checked_sub(4)?, [0; 4]);
    return_if!(!read(incoming, &mut call), None);
    let (caller, mut body) = (branch(incoming, u32::from_le_bytes(call))?, [[0; 4]; 64]);
    return_if!(!read(caller, body.as_flattened_mut()), None);
    for (i, insn) in body.into_iter().map(u32::from_le_bytes).enumerate() {
        let at = caller + 4 * i as u64;
        return_if!(insn == 0xd65f03c0, None); // ret
        if let Some(target) = branch(at, insn) {
            let distance = pc.wrapping_sub(target);
            return_if!(distance == size || distance == size + 4, Some(at + 4));
        }
    }
    None
}

#[cfg(target_arch = "aarch64")]
fn strip_pac(mut ip: u64) -> u64 {
    // XPACLRI uses the CPU's instruction address mask. It is a NOP on
    // pre-PAC CPUs. It needs no signing key and leaves the snapshot intact.
    unsafe { core::arch::asm!("xpaclri", inout("x30") ip, options(nostack, nomem)) };
    ip
}

fn wall_registers(sp: u64, pc: u64, stack: &[u8], _read: impl Fn(u64, &mut [u8]) -> bool) -> Regs {
    let mut regs = [0; REGS];
    (regs[SP], regs[PC]) = (sp, pc);
    let end = sp.saturating_add(stack.len() as u64);
    // Exclude lengths up to 64 KiB and pointers into the snapshot.
    let code = |ip| ip > 64 * 1024 && ip < 1 << 56 && !(sp..=end).contains(&ip);
    let words = stack.as_chunks::<8>().0;
    // x86 callers can have locals before the first saved rbp. AArch64
    // only recovers a frame record at SP, never a deeper caller's FP.
    let (alignment, fp) = if X86 { (8, 6) } else { (16, 29) };
    let limit = if X86 { words.len() } else { 1 };
    let records = words.array_windows::<2>().take(limit);
    let found = records.enumerate().find_map(|(i, record)| {
        let [next, ret] = record.map(u64::from_ne_bytes);
        let frame = sp.saturating_add(8 * i as u64);
        return_if!(!(frame | next).is_multiple_of(alignment), None);
        return_if!(next.saturating_sub(frame) < 16, None);
        let caller = u64::from_ne_bytes(*words.get((next - sp) as usize / 8 + 1)?);
        #[cfg(target_arch = "aarch64")]
        let [ret, caller] = [ret, caller].map(strip_pac);
        (code(ret) && code(caller) && (X86 || (ret | caller) & 3 == 0)).then_some((frame, ret))
    });
    if let Some((frame, _ret)) = found {
        regs[fp] = frame;
        #[cfg(target_arch = "aarch64")]
        {
            // Inline svc uses the frame's own FDE. Only a proven leaf
            // call needs a live LR to reach that frame with SP unchanged.
            regs[30] = leaf_lr(pc, _ret, _read).unwrap_or(0);
        }
    }
    regs
}

impl Task {
    fn wall<'a>(&self, now: u64, buf: &'a mut [u8]) -> Option<Frame<'a>> {
        let Self { pid, tid, .. } = *self;
        let mut line = [0; 256];
        let text = core::str::from_utf8(read(pid, tid, c"syscall", &mut line)).ok()?;
        let mut args = text.split_ascii_whitespace().skip(7);
        let mut next = || {
            let v = args.next()?.as_bytes();
            let (s, base) = v.strip_prefix(b"0x").map_or((v, 10), |h| (h, 16));
            number(s, base).filter(|&v| v != 0)
        };
        let (sp, pc) = (next()?, next()?);
        let sizes = [buf.len(), buf.len().min(4096 - (sp as usize & 4095))];
        let read = |&n: &usize| n >= 16 && copy(pid, sp, &mut buf[..n]);
        let n = sizes.into_iter().find(read).unwrap_or(0);
        let stack = &buf[..n];
        let regs = wall_registers(sp, pc, stack, |addr, buf| copy(pid, addr, buf));
        Some((*self, regs, now, stack))
    }
}

impl State {
    fn drain(&mut self, emit: impl Fn(&mut Tls, Frame, &Comm)) {
        let n = self.entries.len();
        return_if!(n == 0);
        let start = self.cursor % n;
        self.cursor = (start + 1) % n;
        let (mut left, budget) = (256usize, (256 / n).max(4));
        let mut entries = self.entries.iter().cycle().skip(start).take(n);
        let drain = |e: &Entry| {
            // The collector owns the mapping. Only copy published bytes before releasing tail.
            // perf_event_mmap_page publishes data_head and data_tail at 1024.
            let base = e.map.as_ptr();
            let [published, consumed]: &[AtomicU64; 2] = unsafe { &*base.add(1024).cast() };
            let (head, mut tail) = (published.load(Acquire), consumed.load(Relaxed));
            return_if!(tail >= head, false);
            let read = |tail: u64, out: &mut [u8]| {
                return_if!(out.len() as u64 > head - tail);
                let pos = tail as usize & (e.size - 1);
                let (a, b) = out.split_at_mut(out.len().min(e.size - pos));
                // Copy only published ranges. The producer owns the rest.
                unsafe {
                    let ring = base.add(e.page);
                    core::ptr::copy_nonoverlapping(ring.add(pos), a.as_mut_ptr(), a.len());
                    core::ptr::copy_nonoverlapping(ring, b.as_mut_ptr(), b.len());
                }
            };
            let remaining = left.saturating_sub(budget);
            while tail < head && left > remaining {
                let mut header = [0; 8];
                read(tail, &mut header);
                let [a, b, c, d, _, _, lo, hi] = header;
                let len = u16::from_ne_bytes([lo, hi]) as usize;
                if len < 8 || len > e.size || len as u64 > head - tail {
                    tail = head;
                    break;
                }
                if u32::from_ne_bytes([a, b, c, d]) == 9 {
                    let rec = &mut self.scratch[..len];
                    read(tail, rec);
                    if let Some(frame) = Entry::sample(e.task, e.clock, rec) {
                        emit(&mut self.tls, frame, &e.name);
                    }
                    left -= 1;
                }
                tail += len as u64;
            }
            consumed.store(tail, Release);
            left == 0
        };
        entries.any(drain);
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
            if let Some(frame) = t.wall(now, stack) {
                emit(&mut self.tls, frame, &comm(t.pid, t.tid));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn wall_sample_uses_linked_frame_records() {
    let (sp, pc) = (0x7fff_0000u64, 0x401004);
    // Leaf return, a misleading (pointer, length), then two 8-aligned frames.
    let (leaf, ret, outer) = (0x401008, 0x402008, 0x40300c);
    let words = [leaf, sp + 56, 8192, sp + 56, ret, 0, 0, 0, outer];
    let mut stack = words.map(u64::to_ne_bytes);
    let sample = |data: &[u8]| registers(wall_registers(sp, pc, data, |_, _| false), 17);
    let regs = sample(stack.as_flattened());
    assert_eq!((regs[16], regs[19], regs[4]), (pc, sp, sp + 24));
    // Unwind the syscall at rsp+8, then the frame-pointer caller at rbp+16.
    let load = |addr| words[((addr - sp) / 8) as usize];
    let bp = regs[4];
    assert_eq!(load(regs[19]), leaf);
    assert_eq!((load(bp + 8), load(load(bp) + 8)), (ret, outer));
    assert_eq!(sample(stack[..8].as_flattened())[4], 0);
    stack[8] = sp.to_ne_bytes();
    assert_eq!(sample(stack.as_flattened())[4], 0);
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
    let sample = |pc| registers(wall_registers(sp, pc, stack.as_flattened(), read), 17);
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
#[path = "../tests/software_test.rs"]
mod software;
