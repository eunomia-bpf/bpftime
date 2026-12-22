// SPDX-License-Identifier: MIT
use super::*;

impl State {
    pub(super) unsafe fn reconcile(&mut self, now: u64) {
        let pids = &mut self.processes;
        pids.len = 0;
        let mut registered = 0;
        if self.specs.iter().any(|s| s.target <= 0) {
            let me = linux!(39, 172, 0, 0, 0, 0, 0, 0) as i32;
            if let Some(slots) = bpftime_pid_slots(false).as_ref() {
                for slot in slots {
                    let pid = slot.load(Acquire);
                    if pid > 0 && pid != me && !pids.contains(&pid) {
                        pids.push(pid);
                    }
                }
            }
            registered = pids.len;
            let uid = linux!(107, 175, 0, 0, 0, 0, 0, 0) as u32;
            ids(0, |pid| {
                if pid != me && same_uid(pid, uid) && !pids.contains(&pid) {
                    pids.push(pid);
                }
            });
        }
        let tasks = &mut self.tasks;
        tasks.len = 0;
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
            let a = match act.iter().position(|a| a.tid == tid) {
                Some(i) => act.get_mut(i),
                None => act.push(Activity {
                    tid,
                    ..Activity::default()
                }),
            };
            let Some(a) = a else { continue };
            if a.gen != now {
                a.delta = 0;
                if let Some(n) = ticks(read(pid, tid, c"stat", &mut [0; 512])) {
                    a.delta = if a.gen == 0 {
                        u64::from(n > 0)
                    } else {
                        n.saturating_sub(a.ticks)
                    };
                    a.ticks = n;
                }
                a.gen = now;
                a.idle = if a.delta == 0 { a.idle + 1 } else { 0 };
            }
            t.delta = a.delta;
            if let Some(old) = self.wall.iter().find(|w| w.key() == t.key()) {
                t.due = old.due
            }
        }
        act.retain(|a| a.gen == now);
        let live = |pid| pids.contains(&pid) || self.specs.iter().any(|s| s.target == pid);
        self.tls
            .cache
            .retain(|&(p, t, _)| live(p) && act.iter().any(|a| a.tid == t));
        self.tls.scans.retain(|v| live(v.0));
        let filter = tasks.len > 64;
        self.entries.retain(|e| {
            if tasks.iter().any(|t| t.key() == e.task.key())
                && !(filter && act.iter().any(|a| a.tid == e.task.tid && a.idle >= 6))
            {
                return true;
            }
            e.close();
            false
        });
        // Stable hot-first ordering without the generic sort's panic path.
        for i in 1..tasks.len {
            let Some((prev, [item, ..])) = tasks.split_at_mut_checked(i) else {
                break;
            };
            let j = prev.partition_point(|a| a.delta >= item.delta);
            for prior in prev.iter_mut().skip(j) {
                core::mem::swap(prior, item)
            }
        }
        let page = getpagesize().max(1) as usize;
        let stack = bpftime_perf_event_stack();
        let pages = bpftime_perf_event_pages(stack, page);
        let mut limit = [0u64; 2];
        let max = if linux!(97, 163, 7, limit.as_mut_ptr(), 0, 0, 0, 0) == 0 && limit[0] > 256 {
            2048.min(limit[0] as usize / 2)
        } else {
            256
        };
        for &t in tasks.iter() {
            if self.entries.len >= max || (filter && t.delta == 0) {
                break;
            }
            if self.entries.iter().any(|e| e.task.key() == t.key()) {
                continue;
            }
            match Entry::open(t, page, pages, stack) {
                Ok(e) if self.entries.push(e).is_none() => {
                    e.close();
                    break;
                }
                Err(-1) => break,
                _ => {}
            }
        }
        self.wall.len = 0;
        let clients = pids.get(..registered).unwrap_or_default();
        for main in [true, false] {
            for &t in tasks.iter() {
                if self.wall.len == 2048 {
                    return;
                }
                if (t.pid == t.tid) == main && (t.spec.target > 0 || clients.contains(&t.pid)) {
                    self.wall.push(t);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Entry {
    task: Task,
    fd: isize,
    base: Ptr,
    page: usize,
    size: usize,
    tail: u64,
    clock: bool,
    name: [c_char; 16],
}
#[cfg(target_arch = "x86_64")]
const MASK: u64 = 0xff0fff;
#[cfg(target_arch = "aarch64")]
const MASK: u64 = (1 << 33) - 1;
impl Entry {
    pub(super) unsafe fn close(&self) {
        unmap(self.base, self.page + self.size);
        close(self.fd);
    }
    unsafe fn open(mut task: Task, page: usize, mut pages: usize, stack: u32) -> Result<Self, i32> {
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
        let open = |p: *const u64| linux!(298, 241, p, task.tid, -1isize, -1isize, 8, 0);
        let mut fd = open(attr.as_ptr());
        let clock = fd != -22;
        if !clock {
            attr[5] &= !(1 << 25);
            attr[11] = stack as u64;
            fd = open(attr.as_ptr());
        }
        if fd < 0 {
            return Err(0);
        }
        let min = (stack as usize + 4096).div_ceil(page).next_power_of_two();
        loop {
            let size = pages * page;
            let base = map(page + size, fd);
            if base > 0 {
                return Ok(Self {
                    task,
                    fd,
                    base: base as Ptr,
                    page,
                    size,
                    tail: 0,
                    clock,
                    name: comm(task.pid, task.tid),
                });
            }
            if base != -1 || pages <= min {
                close(fd);
                return Err(base as i32);
            }
            pages /= 2;
        }
    }
    unsafe fn read(&self, out: &mut [u8]) {
        let ring = self.base.add(self.page);
        let pos = self.tail as usize & (self.size - 1);
        let n = out.len().min(self.size - pos);
        ring.add(pos).copy_to_nonoverlapping(out.as_mut_ptr(), n);
        ring.copy_to_nonoverlapping(out.as_mut_ptr().add(n), out.len() - n);
    }
}

const REGS: usize = MASK.count_ones() as usize;
const SP: usize = if cfg!(target_arch = "x86_64") { 7 } else { 31 };
const PC: usize = SP + 1;
fn words<const N: usize>(bytes: &mut &[u8]) -> Option<[u64; N]> {
    let (head, tail) = bytes.split_at_checked(N * 8)?;
    *bytes = tail;
    let (words, _) = head.as_chunks();
    Some(words.first_chunk()?.map(u64::from_ne_bytes))
}

impl Task {
    unsafe fn emit(
        &self,
        ctx: Ptr,
        tls: &mut Tls,
        r: [u64; REGS],
        time: u64,
        stack: &[u8],
        name: &[c_char; 16],
    ) {
        let (pid, tid) = (self.pid, self.tid);
        let period = if self.spec.freq { 0 } else { self.spec.rate };
        // perf register order -> bpf_perf_event_data (pt_regs, period, addr).
        #[cfg(target_arch = "x86_64")]
        let mut data = {
            let [ax, bx, cx, dx, si, di, bp, sp, ip, flags, cs, ss, r8, r9, r10, r11, r12, r13, r14, r15] =
                r;
            let cs = if cs == 0 { 0x33 } else { cs };
            let ss = if ss == 0 { 0x2b } else { ss };
            [
                r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, cs, flags,
                sp, ss, period, 0,
            ]
        };
        #[cfg(target_arch = "aarch64")]
        let mut data = {
            let mut out = [0; 36];
            out[..REGS].copy_from_slice(&r);
            out[34] = period;
            out
        };
        let sample = PerfSample {
            pid,
            tid,
            fsbase: tls.resolve(pid, tid),
            stack_rsp: r[SP] as usize,
            stack_data: match stack {
                [] => null(),
                _ => stack.as_ptr(),
            },
            stack_len: stack.len(),
            comm: comm_ptr(name),
            ktime_ns: time,
            ..core::mem::zeroed()
        };
        exec(
            ctx,
            self.spec.prog,
            0,
            &sample,
            data.as_mut_ptr().cast(),
            size_of_val(&data),
        );
    }
    unsafe fn wall(&self, ctx: Ptr, tls: &mut Tls, now: u64, buf: &mut [u8]) -> Option<()> {
        let (pid, tid) = (self.pid, self.tid);
        let mut line = [0; 256];
        let mut args = read(pid, tid, c"syscall", &mut line)
            .split(|b| b.is_ascii_whitespace())
            .filter(|v| !v.is_empty())
            .skip(7);
        let mut next = || {
            let v = args.next()?;
            match v.strip_prefix(b"0x") {
                Some(h) => number(h, 16),
                None => number(v, 10),
            }
            .filter(|v| *v != 0)
        };
        let mut regs = [0; REGS];
        let sp = next()?;
        (regs[SP], regs[PC]) = (sp, next()?);
        let fallback = buf.len().min(4096 - (sp as usize & 4095));
        let n = if copy(pid, sp, buf) {
            buf.len()
        } else if fallback >= 16 && copy(pid, sp, &mut buf[..fallback]) {
            fallback
        } else {
            0
        };
        self.emit(ctx, tls, regs, now, &buf[..n], &comm(pid, tid));
        Some(())
    }
}
impl Entry {
    unsafe fn sample(&self, ctx: Ptr, tls: &mut Tls, mut rest: &[u8]) -> Option<()> {
        let [_, ip, ids, time, abi] = words(&mut rest)?;
        let mut task = self.task;
        if ids as i32 != 0 {
            task.pid = ids as i32
        }
        if ids >> 32 != 0 {
            task.tid = (ids >> 32) as i32
        }
        let mut regs = [0; REGS];
        if abi != 0 {
            regs = words(&mut rest)?;
        }
        if regs[PC] == 0 {
            regs[PC] = ip;
        }
        let mut stack = || {
            let [len] = words(&mut rest)?;
            let (data, mut tail) = rest.split_at_checked(len as usize)?;
            let [used] = words(&mut tail)?;
            data.get(..data.len().min(used as usize))
        };
        let bytes = stack().unwrap_or_default();
        let time = if self.clock { time } else { 0 };
        task.emit(ctx, tls, regs, time, bytes, &self.name);
        Some(())
    }
}
impl State {
    pub(super) unsafe fn drain(&mut self, ctx: Ptr) {
        let n = self.entries.len;
        if n == 0 {
            return;
        }
        let start = self.cursor % n;
        self.cursor = (start + 1) % n;
        let mut left = 256;
        for i in 0..n {
            if left == 0 {
                break;
            }
            let Some(e) = self.entries.get_mut((start + i) % n) else {
                break;
            };
            // perf_event_mmap_page.data_head and data_tail
            let header = e.base.add(1024).cast::<AtomicU64>();
            let head = (*header).load(Acquire);
            let old = e.tail;
            let mut budget = (256 / n).max(4).min(left);
            while e.tail < head && budget > 0 {
                let mut h = [0; 8];
                e.read(&mut h);
                let len = u16::from_ne_bytes([h[6], h[7]]) as usize;
                if len < 8 || len > e.size || len as u64 > head - e.tail {
                    e.tail = head;
                    break;
                }
                if u32::from_ne_bytes([h[0], h[1], h[2], h[3]]) == 9 {
                    let rec = &mut self.scratch[..len];
                    e.read(rec);
                    e.sample(ctx, &mut self.tls, rec);
                    budget -= 1;
                    left -= 1;
                }
                e.tail += len as u64;
            }
            if e.tail != old {
                (*header.add(1)).store(e.tail, Release)
            }
        }
    }
    pub(super) unsafe fn sample_wall(&mut self, ctx: Ptr) {
        let now = bpftime_rs_clock(1);
        let n = self.wall.len;
        if n == 0 || now == 0 {
            return;
        }
        let mut stack = [0; 8192];
        let snap = (bpftime_perf_event_stack() as usize).min(8192);
        let main = self.wall.partition_point(|t| t.pid == t.tid);
        let (mut left, mut background) = (256, 16);
        let workers = (0..n)
            .map(|_| {
                let i = self.wall_cursor % n;
                self.wall_cursor = (i + 1) % n;
                i
            })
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
            t.wall(ctx, &mut self.tls, now, &mut stack[..snap]);
            left -= 1;
            if left == 0 || background == 0 {
                break;
            }
        }
    }
}
