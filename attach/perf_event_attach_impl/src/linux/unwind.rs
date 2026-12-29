// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe `/proc` helpers, glibc TLS discovery, perf sample record decoding,
//! and register conversion.

use super::*;
pub(super) use bpftime_runtime::maps::{proc_file, proc_ids as ids, proc_read as read, same_uid};
use bpftime_runtime::{linux::vm_read as copy, maps, maps::number};

pub(super) const MASK: u64 = if X86 { 0xff0fff } else { (1 << 33) - 1 };
pub(super) const REGS: usize = MASK.count_ones() as usize;
pub(super) const SP: usize = if X86 { 7 } else { 31 };
const PC: usize = SP + 1;

pub(super) type Regs = [u64; REGS];
pub(super) type Frame<'a> = (Task, Regs, u64, &'a [u8]);

pub(super) fn stack_bytes() -> u32 {
    let v = bpftime_runtime::env(c"BPFTIME_PERF_STACK_BYTES", |v| number(v?, 10));
    nonzero(v.unwrap_or(0), 32768).clamp(1024, 65528) as u32 & !7
}

pub(super) fn task_stat(stat: &[u8]) -> Option<(u64, Meta)> {
    let open = stat.iter().position(|&byte| byte == b'(')?;
    let close = stat.iter().rposition(|&byte| byte == b')')?;
    let (mut name, comm, tail) = ([0; 16], stat.get(open + 1..close)?, stat.get(close + 1..)?);
    for (dst, &src) in name[..15].iter_mut().zip(comm) {
        *dst = src as _;
    }
    let mut cols = core::str::from_utf8(tail).ok()?.split_ascii_whitespace();
    let mut col = |skip| number(cols.nth(skip)?.as_bytes(), 10);
    let (flags, cpu) = (u32::try_from(col(6)?).ok()?, col(4)?.wrapping_add(col(0)?));
    let threads = u32::try_from(col(4)?).ok().filter(|&cnt| cnt != 0)?;
    Some((cpu, (flags, threads, name)))
}

// glibc tcbhead_t has two self pointers. Verify the tid offset on
// this thread and validate every candidate against the target task list.
fn tid_offset() -> Option<usize> {
    let (base, pid, cur) = (sys::tp(), sys::pid(), sys::tid().to_ne_bytes());
    let (mut ptr, mut word) = ([0u8; 8], [0u8; 4]);
    let ok = X86 && base != 0 && copy(pid, base + 16, &mut ptr);
    return_if!(!ok || u64::from_ne_bytes(ptr) != base, None);
    let mut offs = core::iter::once(0x2d0).chain((0x100..=0x600).step_by(4));
    offs.find(|&off| copy(pid, base + off as u64, &mut word) && word == cur)
}

fn region(start: u64, end: u64, perms: [u8; 4], line: &[u8]) -> Option<(u64, usize)> {
    let (size, line) = (end.checked_sub(start)?, line.strip_suffix(b"\n")?);
    let private = matches!(perms, [b'r', b'w', _, b'p']);
    let special = |s: &[u8]| matches!(s, b"[heap]" | b"[stack]" | b"[vvar]" | b"[vdso]");
    return_if!(!private || size < 4096 || line.contains(&b'/'), None);
    return_if!(line.split(u8::is_ascii_whitespace).any(special), None);
    let n = if size > 131072 { 65536 } else { size };
    Some((end - n, n as usize))
}

impl Tls {
    pub(super) const EMPTY: Self = Self(Table::EMPTY, Table::EMPTY);

    pub(super) fn reconcile(&mut self, live: impl Fn(i32) -> bool, has_tid: impl Fn(i32) -> bool) {
        self.0.retain(|row| live(row.0) && has_tid(row.1));
        self.1.retain(|row| live(row.0));
    }

    pub(crate) fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        return_if!(pid <= 0 || tid <= 0, 0);
        let key = |entry: &&(i32, i32, u64)| (entry.0, entry.1) == (pid, tid);
        if let Some(entry) = self.0.iter().find(key) {
            return entry.2;
        }
        let now = clock(1);
        return_if!(self.1.iter().any(|row| row.0 == pid && now < row.1), 0);
        let delay = if self.scan(pid) == Some(false) { 1 } else { 30 };
        let found = self.0.iter().find(key).map_or(0, |entry| entry.2);
        some_or_return!(self.1.insert((pid, 0), |row| row.0), found).1 = now + delay * SECOND;
        found
    }

    fn scan(&mut self, pid: i32) -> Option<bool> {
        let off = tid_offset()?;
        let (mut pages, mut tids, mut queue) = (Table::EMPTY, Table::EMPTY, Table::EMPTY);
        (0..64).try_for_each(|_| pages.push([0u8; 2048]).map(|_| ()))?;
        let buf = pages.items_mut().as_flattened_mut();
        ids(pid, |t| tids.push(t).is_some());
        let mut record = |queue: &mut Table<u64>, addr: u64, tcb: &[u8]| {
            let bytes = addr.to_ne_bytes();
            return_if!(!tcb.starts_with(&bytes) || tcb.get(16..24)? != bytes, None);
            let tid = i32::from_ne_bytes(*tcb.get(off..)?.first_chunk()?);
            return_if!(!tids.contains(&tid) || queue.contains(&addr), None);
            queue.push(addr);
            self.0.insert((pid, tid, addr), |v| (v.0, v.1))?.2 = addr;
            Some(())
        };
        let file = proc_file(pid, 0, c"maps")?;
        let fill = |chunk: &mut [u8]| file.read(chunk);
        maps::headers::<8192>(fill, |lo, hi, perms, line| {
            let (addr, len) = some_or_return!(region(lo, hi, perms, line), false);
            return_if!(!copy(pid, addr, &mut buf[..len]), false);
            for idx in (0..len).step_by(16) {
                record(&mut queue, addr + idx as u64, &buf[idx..len]);
            }
            false
        });
        let (list, mut hops, mut i) = (off as u64 - 16, 0, 0);
        while let Some(&addr) = queue.get(i).filter(|_| hops < 4096) {
            i += 1;
            let mut links = [[0; 8]; 2];
            let follow = |link: u64| {
                let next = link.wrapping_sub(list);
                return_if!(link <= list || link & 7 != 0 || queue.contains(&next));
                hops += 1;
                let tcb = &mut buf[..off + 4];
                copy(pid, next, tcb).then(|| record(&mut queue, next, tcb));
            };
            if copy(pid, addr.wrapping_add(list), links.as_flattened_mut()) {
                links.map(u64::from_ne_bytes).into_iter().for_each(follow);
            }
        }
        Some(queue.is_empty())
    }
}

fn words<const N: usize>(bytes: &mut &[u8]) -> Option<[u64; N]> {
    let head = bytes.split_off(..N * 8)?;
    Some(head.as_chunks().0.first_chunk()?.map(u64::from_ne_bytes))
}

pub(super) fn sample(mut task: Task, clock: bool, mut rest: &[u8]) -> Option<Frame<'_>> {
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

// perf register order -> bpf_perf_event_data (pt_regs, period, addr).
#[cfg(target_arch = "x86_64")]
pub(super) fn registers(r: Regs, period: u64) -> [u64; REGS + 3] {
    let [ax, bx, cx, dx, si, di, bp, sp, ip, flags, cs, ss, r8, r9, r10, r11, r12, r13, r14, r15] =
        r;
    let (cs, ss) = (nonzero(cs, 0x33), nonzero(ss, 0x2b));
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, cs, flags, sp, ss,
        period, 0,
    ]
}

#[cfg(target_arch = "aarch64")]
pub(super) fn registers(regs: Regs, period: u64) -> [u64; REGS + 3] {
    let mut out = [0; 36];
    out[..REGS].copy_from_slice(&regs);
    out[34] = period;
    out
}

#[test]
fn comm_and_cpu_ticks() {
    let line = b"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0 0 0 4";
    let (ticks, (flags, threads, name)) = task_stat(line).unwrap();
    assert_eq!((ticks, flags, threads), (579, 6, 4));
    assert_eq!(&name.map(|byte| byte as u8)[..16], b"worker (pool) 0\0");
    assert_eq!(task_stat(b"broken_stat_line"), None);
    let (_, (flags, threads, self_name)) =
        task_stat(read(sys::pid(), sys::pid(), c"stat", &mut [0; 512])).unwrap();
    assert!(flags & 0x00200000 == 0 && threads > 0 && self_name[0] != 0); // PF_KTHREAD
}

#[test]
fn named_thread_mapping() {
    let line = b"1000-3000 rw-p 00000000 00:00 0 [anon:worker]\n";
    let (vma, _) = maps::parse(line).unwrap();
    assert_eq!(region(vma.lo, vma.hi, vma.perms, line), Some((4096, 8192)));
}
