// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

impl State {
    pub(super) fn reconcile(&mut self, now: u64) {
        let pids = &mut self.processes;
        pids.clear();
        let mut registered = 0;
        if self.specs.iter().any(|s| s.target <= 0) {
            let me = unsafe { linux!(39, 172, 0, 0, 0, 0, 0, 0) } as i32;
            for slot in unsafe { pid_slots(false) }.unwrap_or_default() {
                let pid = slot.load(Acquire);
                if pid > 0 && pid != me && !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
            registered = pids.len();
            let uid = unsafe { linux!(107, 175, 0, 0, 0, 0, 0, 0) } as u32;
            ids(0, |pid| {
                if pid != me && same_uid(pid, uid) && !pids.contains(&pid) {
                    pids.push(pid);
                }
            });
        }
        let tasks = &mut self.tasks;
        tasks.clear();
        for &spec in self.specs.iter() {
            let target = core::slice::from_ref(&spec.target);
            let selected = if spec.target > 0 { target } else { &pids[..] };
            for &pid in selected {
                ids(pid, |tid| {
                    tasks.push(Task {
                        spec,
                        pid,
                        tid,
                        delta: 0,
                        due: 0,
                    });
                });
            }
        }
        let act = &mut self.activity;
        for t in tasks.iter_mut() {
            let (pid, tid) = (t.pid, t.tid);
            let fresh = Activity {
                tid,
                ..Default::default()
            };
            let Some(a) = act.find_or_push(|a| a.tid == tid, fresh) else {
                continue;
            };
            if a.gen != now {
                a.delta = 0;
                if let Some(n) = ticks(read(pid, tid, c"stat", &mut [0; 512])) {
                    let delta = n.saturating_sub(a.ticks);
                    a.delta = if a.gen == 0 { n.min(1) } else { delta };
                    a.ticks = n;
                }
                a.gen = now;
                a.idle = if a.delta == 0 { a.idle + 1 } else { 0 };
            }
            t.delta = a.delta;
            let prior = self.wall.iter().find(|w| w.key() == t.key());
            t.due = prior.map_or(0, |w| w.due);
        }
        act.retain(|a| a.gen == now);
        let live = |pid| pids.contains(&pid) || self.specs.iter().any(|s| s.target == pid);
        self.tls
            .cache
            .retain(|&(p, t, _)| live(p) && act.iter().any(|a| a.tid == t));
        self.tls.scans.retain(|v| live(v.0));
        let filter = tasks.len() > 64;
        self.entries.retain(|e| {
            tasks.iter().any(|t| t.key() == e.task.key())
                && !(filter && act.iter().any(|a| a.tid == e.task.tid && a.idle >= 6))
        });
        // Stable hot-first ordering without the generic sort's panic path.
        for i in 1..tasks.len() {
            let delta = tasks[i].delta;
            let j = tasks[..i].partition_point(|a| a.delta >= delta);
            tasks[j..=i].rotate_right(1);
        }
        let page = getpagesize().max(1) as usize;
        let stack = stack_bytes();
        let pages = ring_pages(stack, page);
        let mut limit = [0u64; 2];
        let rc = unsafe { linux!(97, 163, 7, limit.as_mut_ptr(), 0, 0, 0, 0) };
        let max = match limit[0] {
            n if rc == 0 && n > 256 => 2048.min(n as usize / 2),
            _ => 256,
        };
        for &t in tasks.iter() {
            if self.entries.len() >= max || (filter && t.delta == 0) {
                break;
            }
            if self.entries.iter().any(|e| e.task.key() == t.key()) {
                continue;
            }
            let opened = Entry::open(t, page, pages, stack);
            if let Err(-1) = opened.and_then(|e| self.entries.push(e).ok_or(-1)) {
                break;
            }
        }
        self.wall.clear();
        let clients = pids.get(..registered).unwrap_or_default();
        for main in [true, false] {
            for &t in tasks.iter() {
                return_if!(self.wall.len() == 2048);
                if (t.pid == t.tid) == main && (t.spec.target > 0 || clients.contains(&t.pid)) {
                    self.wall.push(t);
                }
            }
        }
    }
}

pub(super) struct Entry {
    task: Task,
    _fd: linux::OwnedFd,
    base: Ptr,
    page: usize,
    size: usize,
    tail: u64,
    clock: bool,
    name: Comm,
}
#[cfg(target_arch = "x86_64")]
const MASK: u64 = 0xff0fff;
#[cfg(target_arch = "aarch64")]
const MASK: u64 = (1 << 33) - 1;
impl Drop for Entry {
    fn drop(&mut self) {
        unsafe { unmap(self.base, self.page + self.size) };
    }
}
impl Entry {
    fn open(mut task: Task, page: usize, mut pages: usize, stack: u32) -> Result<Self, i32> {
        let s = task.spec;
        // perf_event_attr v3 through clockid. IP, TID, TIME, REGS_USER, STACK_USER.
        let mut attr = [0u64; 12];
        attr[0] = 1 | (96 << 32);
        attr[1] = s.config as u64;
        if s.rate == 0 {
            task.spec.rate = if s.freq { 20 } else { SECOND / 20 };
        }
        attr[2] = task.spec.rate;
        attr[3] = 7 | (3 << 12);
        attr[5] = (1 << 5) | (1 << 6) | ((s.freq as u64) << 10) | (1 << 25);
        attr[10] = MASK;
        attr[11] = stack as u64 | (1 << 32);
        let open = |attr: &[u64; 12]| unsafe {
            linux!(298, 241, attr.as_ptr(), task.tid, -1isize, -1isize, 8, 0)
        };
        let mut fd = open(&attr);
        let clock = fd != -22;
        if !clock {
            attr[5] &= !(1 << 25);
            attr[11] = stack as u64;
            fd = open(&attr);
        }
        let fd = unsafe { linux::OwnedFd::from_raw(fd as i32) }.ok_or(0)?;
        let min = min_ring_pages(stack, page);
        loop {
            let size = pages * page;
            let base = map(page + size, fd.as_raw() as isize);
            if base > 0 {
                return Ok(Self {
                    task,
                    _fd: fd,
                    base: base as Ptr,
                    page,
                    size,
                    tail: 0,
                    clock,
                    name: comm(task.pid, task.tid),
                });
            }
            if base != -1 || pages <= min {
                return Err(base as i32);
            }
            pages /= 2;
        }
    }
}

const REGS: usize = MASK.count_ones() as usize;
pub(super) fn min_ring_pages(stack: u32, page: usize) -> usize {
    // Header, IP, PID/TID, time, ABI, registers, stack size, data and dyn_size.
    let record = size_of::<[u64; REGS + 7]>() + stack as usize;
    // Leave one byte free so the ring can distinguish full from empty.
    (record / page + 1).next_power_of_two()
}
pub(super) const SP: usize = if cfg!(target_arch = "x86_64") { 7 } else { 31 };
const PC: usize = SP + 1;
fn words<const N: usize>(bytes: &mut &[u8]) -> Option<[u64; N]> {
    let head = bytes.split_off(..N * 8)?;
    Some(head.as_chunks().0.first_chunk()?.map(u64::from_ne_bytes))
}

type Regs = [u64; REGS];
pub(super) type Frame<'a> = (Task, Regs, u64, &'a [u8]);
pub(super) fn registers(r: Regs, period: u64) -> [u64; REGS + 3] {
    // perf register order -> bpf_perf_event_data (pt_regs, period, addr).
    #[cfg(target_arch = "x86_64")]
    {
        let [ax, bx, cx, dx, si, di, bp, sp, ip, flags, cs, ss, r8, r9, r10, r11, r12, r13, r14, r15] =
            r;
        let cs = if cs == 0 { 0x33 } else { cs };
        let ss = if ss == 0 { 0x2b } else { ss };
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
    const X86: bool = cfg!(target_arch = "x86_64");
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
        let (pid, tid) = (self.pid, self.tid);
        let mut line = [0; 256];
        let mut args = read(pid, tid, c"syscall", &mut line)
            .split(|b| b.is_ascii_whitespace())
            .filter(|v| !v.is_empty())
            .skip(7);
        let mut next = || {
            let v = args.next()?;
            let (s, base) = v.strip_prefix(b"0x").map_or((v, 10), |h| (h, 16));
            number(s, base).filter(|&v| v != 0)
        };
        let (sp, pc) = (next()?, next()?);
        let fallback = buf.len().min(4096 - (sp as usize & 4095));
        let n = if copy(pid, sp, buf) {
            buf.len()
        } else if fallback >= 16 && copy(pid, sp, &mut buf[..fallback]) {
            fallback
        } else {
            0
        };
        let stack = &buf[..n];
        let regs = wall_registers(sp, pc, stack, |addr, buf| copy(pid, addr, buf));
        Some((*self, regs, now, stack))
    }
}
impl Entry {
    fn sample<'a>(&self, mut rest: &'a [u8]) -> Option<Frame<'a>> {
        let [_, ip, ids, time, abi] = words(&mut rest)?;
        let mut task = self.task;
        let valid = |id, fallback| if id == 0 { fallback } else { id };
        task.pid = valid(ids as i32, task.pid);
        task.tid = valid((ids >> 32) as i32, task.tid);
        let mut regs = match abi {
            0 => [0; REGS],
            _ => words(&mut rest)?,
        };
        if regs[PC] == 0 {
            regs[PC] = ip;
        }
        let mut stack = || {
            let [len] = words(&mut rest)?;
            let data = rest.split_off(..len as usize)?;
            let [used] = words(&mut rest)?;
            data.get(..data.len().min(used as usize))
        };
        let time = if self.clock { time } else { 0 };
        Some((task, regs, time, stack().unwrap_or_default()))
    }
}
fn advance(cursor: &mut usize, len: usize) -> usize {
    let start = *cursor % len;
    *cursor = (start + 1) % len;
    start
}

impl State {
    pub(super) fn drain(&mut self, emit: impl Fn(&mut Tls, Frame, &Comm)) {
        let n = self.entries.len();
        return_if!(n == 0);
        let start = advance(&mut self.cursor, n);
        let mut left = 256;
        let (before, after) = self.entries.split_at_mut(start);
        for e in after.iter_mut().chain(before) {
            if left == 0 {
                break;
            }
            // The collector owns the mapping. Only copy published bytes before releasing tail.
            // perf_event_mmap_page publishes data_head and data_tail at 1024.
            let [published, consumed] = unsafe { &*e.base.add(1024).cast::<[AtomicU64; 2]>() };
            let head = published.load(Acquire);
            let read = |tail: u64, out: &mut [u8]| {
                let pos = tail as usize & (e.size - 1);
                let (a, b) = out.split_at_mut(out.len().min(e.size - pos));
                // Borrow only published ranges. The producer owns the rest.
                unsafe {
                    let ring = e.base.add(e.page);
                    a.copy_from_slice(core::slice::from_raw_parts(ring.add(pos), a.len()));
                    b.copy_from_slice(core::slice::from_raw_parts(ring, b.len()));
                }
            };
            let old = e.tail;
            let mut budget = (256 / n).max(4).min(left);
            while e.tail < head && budget > 0 {
                if head - e.tail < 8 {
                    e.tail = head;
                    break;
                }
                let mut header = [0; 8];
                read(e.tail, &mut header);
                let [a, b, c, d, _, _, lo, hi] = header;
                let len = u16::from_ne_bytes([lo, hi]) as usize;
                if len < 8 || len > e.size || len as u64 > head - e.tail {
                    e.tail = head;
                    break;
                }
                if u32::from_ne_bytes([a, b, c, d]) == 9 {
                    let rec = &mut self.scratch[..len];
                    read(e.tail, rec);
                    if let Some(frame) = e.sample(rec) {
                        emit(&mut self.tls, frame, &e.name);
                    }
                    budget -= 1;
                    left -= 1;
                }
                e.tail += len as u64;
            }
            if e.tail != old {
                consumed.store(e.tail, Release)
            }
        }
    }
    pub(super) fn sample_wall(&mut self, emit: impl Fn(&mut Tls, Frame, &Comm)) {
        let now = clock(1);
        let n = self.wall.len();
        return_if!(n == 0 || now == 0);
        let stack = &mut self.scratch[..stack_bytes().min(8192) as usize];
        let main = self.wall.partition_point(|t| t.pid == t.tid);
        let (mut left, mut background) = (256, 16);
        let workers = (0..n)
            .map(|_| advance(&mut self.wall_cursor, n))
            .filter(|&i| i >= main);
        for index in (0..main).chain(workers) {
            let Some(t) = self.wall.get_mut(index).filter(|t| t.due <= now) else {
                continue;
            };
            let mut period = match (t.spec.rate, t.spec.freq) {
                (0, _) => SECOND / 20,
                (v, true) => SECOND / v,
                (v, false) => v,
            };
            if index >= main {
                background -= 1;
                period = period.max((n - main) as u64 * (SECOND / 500));
            }
            t.due = now.wrapping_add(period.max(1_000_000));
            if let Some(frame) = t.wall(now, stack) {
                emit(&mut self.tls, frame, &comm(t.pid, t.tid));
            }
            left -= 1;
            if left == 0 || background == 0 {
                break;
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
