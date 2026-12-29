// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe `/proc` helpers, glibc TLS discovery, perf sample record decoding,
//! register conversion, and blocked-thread wall-clock frame recovery.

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
    pub(super) const EMPTY: Self = Self(Table::EMPTY, Table::EMPTY, Table::EMPTY);

    pub(super) fn reconcile(&mut self, live: impl Fn(i32) -> bool, has_tid: impl Fn(i32) -> bool) {
        self.0.retain(|row| live(row.0) && has_tid(row.1));
        self.1.retain(|row| {
            row.2 = !0;
            live(row.0)
        });
        self.2.truncate(0);
    }

    pub(super) fn exec_contains(&mut self, pid: i32, ip: u64) -> bool {
        let row = some_or_return!(self.1.insert(Pid(pid, 0, !0, 0), |row| row.0), false);
        if row.2 == !0 {
            let lo = self.2.len();
            if let Some(file) = proc_file(pid, 0, c"maps") {
                exec_ranges(|buf| file.read(buf), &mut self.2);
            }
            (row.2, row.3) = (lo, self.2.len());
        }
        in_exec_ranges(&self.2[row.2..row.3], ip)
    }

    pub(crate) fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        return_if!(pid <= 0 || tid <= 0, 0);
        let key = |v: &&(i32, i32, u64)| (v.0, v.1) == (pid, tid);
        if let Some(v) = self.0.iter().find(key) {
            return v.2;
        }
        let now = clock(1);
        return_if!(self.1.iter().any(|row| row.0 == pid && now < row.1), 0);
        let delay = if self.scan(pid) == Some(false) { 1 } else { 30 };
        let found = self.0.iter().find(key).map_or(0, |v| v.2);
        some_or_return!(self.1.insert(Pid(pid, 0, !0, 0), |v| v.0), found).1 = now + delay * SECOND;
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
pub(super) fn registers(r: Regs, period: u64) -> [u64; REGS + 3] {
    let mut out = [0; 36];
    out[..REGS].copy_from_slice(&r);
    out[34] = period;
    out
}

// A saved LR belongs to the frame at SP. Decode its incoming BL and
// look for the direct BL to the sampled glibc leaf in that function.
// Only the address following this second BL can be the leaf's live LR.
#[cfg(target_arch = "aarch64")]
fn leaf_lr(pc: u64, saved: u64, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<u64> {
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

// Append strict r-xp ((prot & 7) == 5) ranges for one /proc/<pid>/maps read.
fn exec_ranges(fill: impl FnMut(&mut [u8]) -> usize, out: &mut Table<(u64, u64)>) {
    maps::headers::<8192>(fill, |lo, hi, perms, _| {
        (maps::prot(perms) & 7 == 5).then(|| out.push((lo, hi)));
        false
    });
}

fn in_exec_ranges(ranges: &[(u64, u64)], ip: u64) -> bool {
    let idx = ranges.partition_point(|&(_, hi)| hi <= ip);
    ranges.get(idx).is_some_and(|&(lo, hi)| ip >= lo && ip < hi)
}

pub(super) fn wall_registers(
    sp: u64,
    pc: u64,
    stack: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
) -> Regs {
    let mut regs = [0; REGS];
    (regs[SP], regs[PC]) = (sp, pc);
    let end = sp.saturating_add(stack.len() as u64);
    // Exclude lengths up to 64 KiB and pointers into the snapshot.
    let mut code = |ip| {
        ip > 64 * 1024 && ip < 1 << 56 && !(sp..=end).contains(&ip) && (!X86 || read(ip, &mut [0]))
    };
    let words = stack.as_chunks::<8>().0;
    // x86 callers can have locals before the first saved rbp. AArch64
    // only recovers a frame record at SP, never a deeper caller's FP.
    let (alignment, fp) = if X86 { (8, 6) } else { (16, 29) };
    let limit = if X86 { words.len() } else { 1 };
    let records = words.array_windows::<2>().take(limit);
    let found = records.enumerate().find_map(|(i, record)| {
        let [next, ret] = record.map(u64::from_ne_bytes);
        let frame = sp.saturating_add(8 * i as u64);
        let unaligned = !(frame | next).is_multiple_of(alignment);
        return_if!(unaligned || next.saturating_sub(frame) < 16, None);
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
            regs[30] = leaf_lr(pc, _ret, read).unwrap_or(0);
        }
    }
    regs
}

pub(super) fn wall<'a>(t: Task, now: u64, buf: &'a mut [u8], tls: &mut Tls) -> Option<Frame<'a>> {
    let mut line = [0; 256];
    let text = core::str::from_utf8(read(t.pid, t.tid, c"syscall", &mut line)).ok()?;
    let mut args = text.split_ascii_whitespace().skip(7);
    let mut next = || {
        let raw = args.next()?.as_bytes();
        let (digits, base) = raw.strip_prefix(b"0x").map_or((raw, 10), |h| (h, 16));
        number(digits, base).filter(|&val| val != 0)
    };
    let (sp, pc) = (next()?, next()?);
    let sizes = [buf.len(), buf.len().min(4096 - (sp as usize & 4095))];
    let read_stack = |&n: &usize| n >= 16 && copy(t.pid, sp, &mut buf[..n]);
    let n = sizes.into_iter().find(read_stack).unwrap_or(0);
    let regs = wall_registers(sp, pc, &buf[..n], |addr, out| {
        (!X86 || tls.exec_contains(t.pid, addr)) && copy(t.pid, addr, out)
    });
    Some((t, regs, now, &buf[..n]))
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

#[cfg(target_arch = "x86_64")]
#[test]
fn wall_sample_uses_linked_frame_records() {
    static DATA: u64 = 0;
    let me = bpftime_runtime::linux::tid();
    let stack_var = 0u64;
    let (stack_addr, data_addr) = ((&raw const stack_var) as u64, (&raw const DATA) as u64);
    let heap = linux::MappedRegion::writable(4096).unwrap();
    let heap_addr = heap.as_ptr() as u64;
    let (ret, outer) = (
        wall_sample_uses_linked_frame_records as *const () as u64,
        stack_bytes as *const () as u64,
    );
    let (sp, pc) = (0x7fff_0000u64, outer);
    let mut exec_maps = Table::EMPTY;
    let file = proc_file(me, 0, c"maps").unwrap();
    exec_ranges(|buf| file.read(buf), &mut exec_maps);
    let read = |addr, buf: &mut [u8]| copy(me, addr, buf) && in_exec_ranges(&exec_maps, addr);
    let sample = |data: &[u8]| registers(wall_registers(sp, pc, data, read), 17);
    // Leaf return, a misleading (pointer, length), then two 8-aligned frames.
    let words = [ret, sp + 56, 8192, sp + 56, ret, 0, 0, 0, outer];
    let mut stack = words.map(u64::to_ne_bytes);
    let regs = sample(stack.as_flattened());
    assert_eq!((regs[16], regs[19], regs[4]), (pc, sp, sp + 24));
    // Unwind the syscall at rsp+8, then the frame-pointer caller at rbp+16.
    let load = |addr| words[((addr - sp) / 8) as usize];
    let bp = regs[4];
    assert_eq!(load(regs[19]), ret);
    assert_eq!((load(bp + 8), load(load(bp) + 8)), (ret, outer));
    assert_eq!(sample(stack[..8].as_flattened())[4], 0);
    for caller in [sp, 0xdead_beef] {
        stack[8] = caller.to_ne_bytes();
        assert_eq!(sample(stack.as_flattened())[4], 0);
    }
    // #1963: real stack, anon rw-p, static data, and unmapped addresses are
    // rejected before matching a valid shallow r-xp frame whose outer saved rbp is 0.
    assert!(read(ret, &mut [0]) && read(outer, &mut [0]));
    for bad in [stack_addr, heap_addr, data_addr, 0xdead_beef] {
        assert!(!read(bad, &mut [0]));
    }
    let maps = |mut line: &[u8]| {
        let mut parsed = Table::EMPTY;
        let fill = |buf: &mut [u8]| {
            let n = buf.len().min(line.len());
            buf[..n].copy_from_slice(&line[..n]);
            line = &line[n..];
            n
        };
        exec_ranges(fill, &mut parsed);
        in_exec_ranges(&parsed, 0x10_0000)
    };
    assert!(maps(b"100000-101000 r-xp 0 00:00 0\n"));
    for bad in [
        &b"100000-101000 rwxp 0 00:00 0\n"[..],
        b"100000-101000 rw-p 0 00:00 0\n",
        b"100000-101000 --xp 0 00:00 0\n",
    ] {
        assert!(!maps(bad));
    }
    let mut mixed = [sp + 88; 13];
    mixed[11] = 0;
    let slots = [
        ret,
        stack_addr,
        heap_addr,
        data_addr,
        0xdead_beef,
        ret,
        outer,
    ];
    for (i, v) in slots.into_iter().enumerate() {
        mixed[i * 2] = v;
    }
    assert_eq!(
        sample(mixed.map(u64::to_ne_bytes).as_flattened())[4],
        sp + 72
    );
}

#[test]
fn exec_ranges_reused_within_reconcile_epoch() {
    let me = sys::pid();
    let code_addr = exec_ranges_reused_within_reconcile_epoch as *const () as u64;
    let stack_var = 0u64;
    let stack_addr = (&raw const stack_var) as u64;
    let mut tls = Tls::EMPTY;
    for _ in 0..500 {
        assert!(tls.exec_contains(me, code_addr));
        assert!(!tls.exec_contains(me, stack_addr));
    }
    assert_eq!(tls.1.len(), 1);
    assert!(!tls.2.is_empty());
    tls.reconcile(|_| true, |_| true);
    assert!(tls.2.is_empty() && tls.1[0].2 == !0);
    assert!(tls.exec_contains(me, code_addr));
    assert_eq!(tls.1.len(), 1);
}
