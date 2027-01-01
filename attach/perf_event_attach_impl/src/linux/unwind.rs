// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe `/proc` helpers, glibc TLS discovery, perf sample record decoding,
//! and register conversion.

use super::*;
pub(super) use maps::{number, proc_file, proc_ids as ids, proc_read as read, same_uid};

pub(super) const MASK: u64 = if X86 { 0xff0fff } else { (1 << 33) - 1 };
pub(super) const REGS: usize = MASK.count_ones() as usize;
pub(super) const SP: usize = if X86 { 7 } else { 31 };

pub(super) type Regs = [u64; REGS];
pub(super) type Frame<'a> = (Task, Regs, u64, &'a [u8]);
type Fill<'a> = &'a mut dyn FnMut(&mut [u8]) -> usize;
type Read<'a> = &'a dyn Fn(u64, &mut [u8]) -> bool;

pub(super) fn task_stat(stat: &[u8]) -> Option<(u64, Meta)> {
    let (comm, tail) = maps::proc_stat(stat)?;
    let mut name = [0; 16];
    name[..15]
        .iter_mut()
        .zip(comm)
        .for_each(|(d, &s)| *d = s as _);
    let mut cols = core::str::from_utf8(tail).ok()?.split_ascii_whitespace();
    let mut col = |skip| number(cols.nth(skip)?.as_bytes(), 10);
    let (flags, cpu) = (u32::try_from(col(6)?).ok()?, col(4)?.wrapping_add(col(0)?));
    let threads = u32::try_from(col(4)?).ok().filter(|&cnt| cnt != 0)?;
    Some((cpu, (flags, threads, name)))
}

fn load<const N: usize>(addr: u64, read: Read<'_>) -> Option<[u64; N]> {
    let mut raw = [[0u8; 8]; N];
    read(addr, raw.as_flattened_mut()).then(|| raw.map(u64::from_ne_bytes))
}

// Verify glibc `[list.next, list.prev, tid]` at `list` (`delta = list - tp`):
// readable `tcbhead_t.dtv` (`tp + 8` on x86_64, `tp` on aarch64) and reciprocal list links.
fn valid_tls(delta: i64, tp: u64, list: u64, mut raw: &[u8], read: Read<'_>) -> bool {
    let ptr_ok = |addr: u64| (4096..=u64::MAX - 8).contains(&addr) && addr & 7 == 0;
    let [next, prev] = some_or_return!(words(&mut raw), false);
    let ok = tp >= 4096 && tp & 15 == 0 && ptr_ok(next) && ptr_ok(prev);
    return_if!(!ok || next == list || prev == list, false);
    let [dtv] = some_or_return!(load(tp + if delta > 0 { 8 } else { 0 }, read), false);
    let links = load(next + 8, read) == Some([list]) && load(prev, read) == Some([list]);
    ptr_ok(dtv) && load::<1>(dtv, read).is_some() && links
}

// Calibrate `delta = list - tp` on the collector thread for x86_64 or aarch64 glibc.
fn tid_delta(x86: bool, base: u64, tid: i32, read: Read<'_>) -> Option<i64> {
    return_if!(base < 4096 || base & 15 != 0 || tid <= 0, None);
    let (expected, mut raw) = (tid.to_ne_bytes(), [0u8; 20]);
    let (hint, lo, hi) = if x86 {
        (0x2c0, 0xf0, 0x5f0)
    } else {
        (-0x680i64, 0x110, 0x1010)
    };
    let range = (lo..=hi).step_by(8).map(|off| hint.signum() * off);
    core::iter::once(hint).chain(range).find(|&delta| {
        let list = some_or_return!(base.checked_add_signed(delta), false);
        read(list, &mut raw) && raw[16..20] == expected && valid_tls(delta, base, list, &raw, read)
    })
}

fn region(start: u64, end: u64, perms: [u8; 4], line: &[u8]) -> Option<(u64, usize)> {
    let (size, line) = (end.checked_sub(start)?, line.strip_suffix(b"\n")?);
    let private = matches!(perms, [b'r', b'w', _, b'p']);
    let special = |tok: &[u8]| matches!(tok, b"[heap]" | b"[stack]" | b"[vvar]" | b"[vdso]");
    return_if!(!private || size < 4096 || line.contains(&b'/'), None);
    return_if!(line.split(u8::is_ascii_whitespace).any(special), None);
    let window = size.min(131072);
    Some((end - window, window as usize))
}

impl Tls {
    pub(super) const EMPTY: Self = Self(Table::EMPTY, Table::EMPTY);

    pub(crate) fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        return_if!(pid <= 0 || tid <= 0, 0);
        let key = |entry: &&(i32, i32, u64)| (entry.0, entry.1) == (pid, tid);
        let cached = self.0.iter().find(key).map_or(0, |entry| entry.2);
        return_if!(cached != 0, cached);
        let now = clock(1);
        return_if!(self.1.iter().any(|row| row.0 == pid && now < row.1), 0);
        let scanned = (|| {
            let reader = |who| move |addr, dst: &mut [u8]| linux::vm_read(who, addr, dst);
            let delta = tid_delta(X86, sys::tp(), sys::tid(), &reader(sys::pid()))?;
            let (mut tids, file) = (Table::EMPTY, proc_file(pid, 0, c"maps")?);
            ids(pid, |tid| tids.push(tid).is_some());
            Some(self.scan(pid, delta, &tids, &mut |dst| file.read(dst), &reader(pid)))
        })();
        let delay = if scanned == Some(true) { 1 } else { 30 };
        let found = self.0.iter().find(key).map_or(0, |entry| entry.2);
        some_or_return!(self.1.insert((pid, 0), |row| row.0), found).1 = now + delay * SECOND;
        found
    }

    fn scan(&mut self, pid: i32, delta: i64, tids: &[i32], fill: Fill<'_>, read: Read<'_>) -> bool {
        let neg = some_or_return!(delta.checked_neg().filter(|_| !tids.is_empty()), false);
        linux::with_anon(131072, |buf| {
            let mut queue = Table::EMPTY;
            let mut record = |queue: &mut Table<u64>, list: u64, raw: &[u8], must_live: bool| {
                let tid = i32::from_ne_bytes(*raw.get(16..)?.first_chunk()?);
                let live = tid > 0 && tids.contains(&tid);
                let tp = list.checked_add_signed(neg)?;
                let skip = (must_live && !live) || queue.contains(&list);
                return_if!(skip || !valid_tls(delta, tp, list, raw, read), None);
                queue.push(list);
                let key = |row: &(i32, i32, u64)| (row.0, row.1);
                if live {
                    if let Some(row) = self.0.insert((pid, tid, tp), key) {
                        row.2 = tp;
                    }
                }
                Some(())
            };
            maps::headers::<8192>(fill, |lo, hi, perms, line| {
                let (addr, len) = some_or_return!(region(lo, hi, perms, line), false);
                let dst = some_or_return!(buf.get_mut(..len), false);
                return_if!(!read(addr, dst), false);
                let shift = (0u64.wrapping_sub(addr.wrapping_add_signed(neg)) & 15) as usize;
                for idx in (shift..len.saturating_sub(19)).step_by(16) {
                    if let Some(raw) = buf.get(idx..len) {
                        record(&mut queue, addr + idx as u64, raw, true);
                    }
                }
                false
            });
            let (mut hops, mut cursor, mut raw) = (0usize, 0usize, [0u8; 20]);
            while let Some(&list) = queue.get(cursor).filter(|_| hops < 4096) {
                cursor += 1;
                for link in load::<2>(list, read).into_iter().flatten() {
                    if link >= 4096 && link & 7 == 0 && !queue.contains(&link) {
                        hops += 1;
                        if read(link, &mut raw) {
                            record(&mut queue, link, &raw, false);
                        }
                    }
                }
            }
            !queue.is_empty()
        })
        .unwrap_or(false)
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
    regs[SP + 1] = nonzero(regs[SP + 1], ip);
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
    let (ticks, (flags, threads, name)) = task_stat(line).expect("stat");
    assert_eq!((ticks, flags, threads), (579, 6, 4));
    assert_eq!(
        name.map(|byte| byte.to_ne_bytes()[0]),
        *b"worker (pool) 0\0"
    );
    assert_eq!(task_stat(b"broken_stat_line"), None);
    let (_, (flags, threads, self_name)) =
        task_stat(read(sys::pid(), sys::pid(), c"stat", &mut [0; 512])).expect("stat");
    assert!(flags & 0x00200000 == 0 && threads > 0 && self_name[0] != 0); // PF_KTHREAD
}

#[test]
fn named_thread_mapping() {
    let line = b"1000-3000 rw-p 00000000 00:00 0 [anon:worker]\n";
    let (vma, _) = maps::parse(line).expect("maps");
    assert_eq!(region(vma.lo, vma.hi, vma.perms, line), Some((4096, 8192)));
}

#[test]
fn aarch64_variant1_tls_calibration_and_scan() {
    let (base, mut mem) = (0xffff_8000_0000u64, std::vec![0u8; 0x40000]);
    let (dtv, user_head, used_head) = (base + 0x80, base + 0x100, base + 0x120);
    let put = |mem: &mut [u8], addr: u64, val: u64| {
        mem[(addr - base) as usize..][..8].copy_from_slice(&val.to_ne_bytes());
    };
    let link = |mem: &mut [u8], nodes: &[u64]| {
        for (idx, &node) in nodes.iter().enumerate() {
            put(mem, node, nodes[(idx + 1) % nodes.len()]);
            put(mem, node + 8, nodes[(idx + nodes.len() - 1) % nodes.len()]);
        }
    };
    // Guard aarch64 Variant I: -0x688 delta, nonzero private, decoys, 64K/8M tail, dead-node BFS.
    let tps = [0x900, 0x18800, 0x30c00, 0x31c00].map(|off| base + off);
    let [main, w1, dead, w2] = tps;
    for (tp, tid) in tps.into_iter().zip([5000, 5001, 5055, 5002]) {
        put(&mut mem, tp, dtv);
        put(&mut mem, tp + 8, 0xdead_beef_cafe_babe);
        put(&mut mem, tp - 0x678, tid);
    }
    put(&mut mem, main - 0x300, 5000);
    link(&mut mem, &[main - 0x310]);
    put(&mut mem, main - 0x480, 5000);
    put(&mut mem, main - 0x490, user_head + 0x40);
    put(&mut mem, main - 0x488, user_head + 0x40);
    link(&mut mem, &[user_head, main - 0x688]);
    link(&mut mem, &[used_head, w1 - 0x688, dead - 0x688, w2 - 0x688]);
    let read = |mem: &[u8], addr: u64, dst: &mut [u8]| {
        let off = some_or_return!(addr.checked_sub(base), false) as usize;
        let src = some_or_return!(mem.get(off..off + dst.len()), false);
        dst.copy_from_slice(src);
        true
    };
    let cal = |mem: &[u8]| tid_delta(false, main, 5000, &|addr, dst| read(mem, addr, dst));
    assert_eq!(cal(&mem), Some(-0x688));
    let mut maps: &[u8] = b"ffff80000000-ffff80010000 rw-p 0 00:00 0\n\
                            ffff7f830000-ffff80030000 rw-p 0 00:00 0\n";
    let (mut tls, reader) = (Tls::EMPTY, |addr, dst: &mut [u8]| read(&mem, addr, dst));
    let mut fill = |dst: &mut [u8]| std::io::Read::read(&mut maps, dst).expect("read");
    assert!(tls.scan(100, -0x688, &[5000, 5001, 5002], &mut fill, &reader));
    let expect = [(100, 5000, main), (100, 5001, w1), (100, 5002, w2)];
    assert_eq!(&*tls.0, &expect);
    for bad_dtv in [0u64, dtv | 3, 0xffff_6000_0000] {
        put(&mut mem, main, bad_dtv);
        assert_eq!(cal(&mem), None);
    }
}
