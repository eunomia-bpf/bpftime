// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe `/proc` helpers, glibc TLS discovery, perf sample record decoding,
//! register conversion, and blocked-thread wall-clock frame recovery.

#[cfg(target_arch = "aarch64")]
use super::strip_pac;
use super::{linux, nonzero, tid_offset, Comm, Table, Task, SECOND, X86};
use bpftime_attach_common::{linux::OwnedFd, maps, number, sys::vm_read as copy};
use bpftime_runtime::{clock, return_if, some_or_return};
use core::ffi::{c_char, CStr};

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

pub(super) fn comm(pid: i32, tid: i32) -> Comm {
    let mut buf = [0; 16];
    let name = read(pid, tid, c"comm", &mut buf[..15]);
    buf[name.strip_suffix(b"\n").unwrap_or(name).len()] = 0;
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
    let st = path(pid, 0, c"", &mut [0; 64]).and_then(|p| linux::stat(-100, p));
    st.is_some_and(|s| (s[3] >> if X86 { 32 } else { 0 }) as u32 == uid)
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

// TLS fsbase cache and per-PID scan backoff. The 128 KiB remote-read window
// and BFS scratch tables are mapped transiently only on a cache miss.
pub(super) struct Tls {
    pub(super) cache: Table<(i32, i32, u64)>,
    pub(super) scans: Table<(i32, u64)>,
}

impl Tls {
    pub(crate) fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        return_if!(pid <= 0 || tid <= 0, 0);
        let key = |v: &&(i32, i32, u64)| (v.0, v.1) == (pid, tid);
        if let Some(v) = self.cache.iter().find(key) {
            return v.2;
        }
        let now = clock(1);
        return_if!(self.scans.iter().any(|&(p, t)| p == pid && now < t), 0);
        let empty = self.scan(pid).unwrap_or(true);
        let delay = if empty { 30 } else { 1 };
        let found = self.cache.iter().find(key).map_or(0, |v| v.2);
        some_or_return!(self.scans.insert((pid, 0), |v| v.0), found).1 = now + delay * SECOND;
        found
    }

    fn scan(&mut self, pid: i32) -> Option<bool> {
        let off = tid_offset()?;
        let (mut pages, mut tids, mut queue) = (Table::EMPTY, Table::EMPTY, Table::EMPTY);
        for _ in 0..64 {
            pages.push([0u8; 2048])?;
        }
        let buf = pages.items_mut().as_flattened_mut();
        ids(pid, |t| tids.push(t).is_some());
        let mut record = |queue: &mut Table<u64>, addr: u64, tcb: &[u8]| {
            let bytes = addr.to_ne_bytes();
            return_if!(!tcb.starts_with(&bytes) || tcb.get(16..24)? != bytes, None);
            let tid = i32::from_ne_bytes(*tcb.get(off..)?.first_chunk()?);
            return_if!(!tids.contains(&tid) || queue.contains(&addr), None);
            queue.push(addr);
            self.cache.insert((pid, tid, addr), |v| (v.0, v.1))?.2 = addr;
            Some(())
        };
        let file = proc_file(pid, 0, c"maps")?;
        let fill = |b: &mut [u8]| file.read(b);
        maps::headers::<8192>(fill, |lo, hi, perms, line| {
            let (addr, len) = some_or_return!(region(lo, hi, perms, line), false);
            return_if!(!copy(pid, addr, &mut buf[..len]), false);
            for i in (0..len).step_by(16) {
                record(&mut queue, addr + i as u64, &buf[i..len]);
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
                return_if!(!copy(pid, next, tcb));
                record(&mut queue, next, tcb);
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

// Collect strict r-xp ((prot & 7) == 5) ranges once per wall sample so candidate
// return addresses are verified in O(log N) without reopening /proc/<pid>/maps.
fn exec_ranges(fill: impl FnMut(&mut [u8]) -> usize, out: &mut Table<(u64, u64)>) {
    out.truncate(0);
    maps::headers::<512>(fill, |lo, hi, perms, _| {
        if maps::prot(perms) & 7 == 5 {
            out.push((lo, hi));
        }
        false
    });
}

fn in_exec_ranges(ranges: &[(u64, u64)], ip: u64) -> bool {
    let i = ranges.partition_point(|&(_, hi)| hi <= ip);
    return_if!(i >= ranges.len(), false);
    (ranges[i].0..ranges[i].1).contains(&ip)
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

pub(super) fn wall<'a>(
    task: Task,
    now: u64,
    buf: &'a mut [u8],
    maps: &mut Table<(u64, u64)>,
) -> Option<Frame<'a>> {
    let Task { pid, tid, .. } = task;
    let mut line = [0; 256];
    let text = core::str::from_utf8(read(pid, tid, c"syscall", &mut line)).ok()?;
    let mut args = text.split_ascii_whitespace().skip(7);
    let mut next = || {
        let raw = args.next()?.as_bytes();
        let (digits, base) = raw.strip_prefix(b"0x").map_or((raw, 10), |h| (h, 16));
        number(digits, base).filter(|&val| val != 0)
    };
    let (sp, pc) = (next()?, next()?);
    let sizes = [buf.len(), buf.len().min(4096 - (sp as usize & 4095))];
    let read_stack = |&n: &usize| n >= 16 && copy(pid, sp, &mut buf[..n]);
    let n = sizes.into_iter().find(read_stack).unwrap_or(0);
    let stack = &buf[..n];
    let mut loaded = false;
    let regs = wall_registers(sp, pc, stack, |addr, out| {
        return_if!(!copy(pid, addr, out), false);
        return_if!(!X86, true);
        if !core::mem::replace(&mut loaded, true) {
            let file = proc_file(pid, 0, c"maps");
            exec_ranges(|chunk| file.as_ref().map_or(0, |f| f.read(chunk)), maps);
        }
        in_exec_ranges(maps, addr)
    });
    Some((task, regs, now, stack))
}

#[test]
fn comm_and_cpu_ticks() {
    let line = b"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0";
    assert_eq!(ticks(line), Some(579));
    assert_eq!(ticks(b"broken_stat_line"), None);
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
    let me = bpftime_attach_common::sys::tid();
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
