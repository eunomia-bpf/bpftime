// SPDX-License-Identifier: MIT
use super::*;

// glibc tcbhead_t has two self pointers. Verify the tid offset on
// this thread and validate every candidate against the target task list.
unsafe fn tid_offset() -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        let base: *const u8;
        core::arch::asm!("mov {}, fs:[0]",out(reg)base);
        if !base.is_null() && base.add(16).cast::<*const u8>().read() == base {
            let id = linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32;
            return core::iter::once(0x2d0)
                .chain((0x100..=0x600).step_by(4))
                .find(|&i| base.add(i).cast::<i32>().read() == id);
        }
    }
    None
}
fn is_tcb(bytes: &[u8], base: u64) -> bool {
    let addr = base.to_ne_bytes();
    bytes.starts_with(&addr) && bytes.get(16..24) == Some(&addr)
}
fn region(s: &[u8]) -> Option<(u64, usize)> {
    let mut fields = s.splitn(3, |&b| b == b'-' || b == b' ');
    let start = number(fields.next()?, 16)?;
    let end = number(fields.next()?, 16)?;
    let size = end.checked_sub(start)?;
    if size < 4096
        || !matches!(fields.next()?, [b'r', b'w', _, b'p', ..])
        || s.contains(&b'/')
        || s.split(|&b| b == b' ')
            .any(|f| matches!(f, b"[heap]" | b"[stack]" | b"[vvar]" | b"[vdso]"))
    {
        return None;
    }
    let n = if size > 131072 { 65536 } else { size };
    Some((end - n, n as usize))
}
pub(super) struct Tls {
    pub cache: Table<(i32, i32, u64)>,
    pub scans: Table<(i32, u64)>,
    tids: Table<i32>,
    queue: Table<u64>,
    buf: [u8; 131072],
}
impl Tls {
    pub unsafe fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        if pid <= 0 || tid <= 0 {
            return 0;
        }
        let key = |(p, t, _): &&(i32, i32, u64)| *p == pid && *t == tid;
        if let Some(v) = self.cache.iter().find(key) {
            return v.2;
        }
        let now = bpftime_runtime_rs::prog::clock(1);
        if self.scans.iter().any(|&(p, t)| p == pid && now < t) {
            return 0;
        }
        self.queue.len = 0;
        self.tids.len = 0;
        if let Some(off) = tid_offset() {
            ids(pid, |t| {
                self.tids.push(t);
            });
            self.scan(pid, off);
        }
        self.scans.retain(|v| v.0 != pid);
        let delay = if self.queue.len == 0 { 30 } else { 1 };
        self.scans.push((pid, now + delay * SECOND));
        self.cache.iter().find(key).map_or(0, |v| v.2)
    }
    fn record(&mut self, pid: i32, addr: u64, tid: i32) {
        if self.tids.contains(&tid) && !self.queue.contains(&addr) {
            self.queue.push(addr);
            if let Some(e) = self.cache.iter_mut().find(|e| e.0 == pid && e.1 == tid) {
                e.2 = addr
            } else {
                self.cache.push((pid, tid, addr));
            }
        }
    }
    fn scan(&mut self, pid: i32, off: usize) {
        let Some(file) = File::open(pid, 0, c"maps") else {
            return;
        };
        let mut lines = [0; 8192];
        let mut used = 0;
        while let Some(rest) = lines.get_mut(used..) {
            let n = file.read(rest);
            if n == 0 {
                break;
            }
            let end = used + n;
            let Some(chunk) = lines.get(..end) else { break };
            let mut parts = chunk.split(|&b| b == b'\n');
            used = parts.next_back().unwrap_or_default().len();
            for (addr, len) in parts.filter_map(region) {
                let Some(dst) = self.buf.get_mut(..len) else {
                    continue;
                };
                if !copy(pid, addr, dst) {
                    continue;
                }
                for i in (0..=len - off - 4).step_by(16) {
                    let base = addr + i as u64;
                    let Some(tcb) = self.buf.get(i..) else { break };
                    if is_tcb(tcb, base) {
                        if let Some(id) = tcb.get(off..).and_then(|s| s.first_chunk()) {
                            self.record(pid, base, i32::from_ne_bytes(*id));
                        }
                    }
                }
            }
            if used <= end {
                lines.copy_within(end - used..end, 0);
            }
        }
        let list = off as u64 - 16;
        let mut i = 0;
        let mut hops = 0;
        while let Some(&addr) = self.queue.get(i).filter(|_| hops < 4096) {
            i += 1;
            let mut links = [0; 16];
            if !copy(pid, addr + list, &mut links) {
                continue;
            }
            for bytes in links.as_chunks::<8>().0 {
                let link = u64::from_ne_bytes(*bytes);
                if link <= list || link & 7 != 0 || self.queue.contains(&(link - list)) {
                    continue;
                }
                hops += 1;
                let next = link - list;
                let mut hdr = [0; 24];
                let mut id = [0; 4];
                if copy(pid, next, &mut hdr)
                    && is_tcb(&hdr, next)
                    && copy(pid, next.wrapping_add(off as u64), &mut id)
                {
                    self.record(pid, next, i32::from_ne_bytes(id));
                }
            }
        }
    }
}

#[test]
fn named_thread_mapping() {
    let line = b"1000-3000 rw-p 00000000 00:00 0 [anon:worker]";
    assert_eq!(region(line), Some((4096, 8192)));
}
