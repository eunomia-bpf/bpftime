// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;

fn is_tcb(bytes: &[u8], base: u64) -> bool {
    let addr = base.to_ne_bytes();
    bytes.starts_with(&addr) && bytes.get(16..24) == Some(&addr)
}
fn region(start: u64, end: u64, perms: [u8; 4], line: &[u8]) -> Option<(u64, usize)> {
    let size = end.checked_sub(start)?;
    if size < 4096
        || !matches!(perms, [b'r', b'w', _, b'p'])
        || !line.ends_with(b"\n")
        || line.contains(&b'/')
        || line
            .split(u8::is_ascii_whitespace)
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
    pub fn resolve(&mut self, pid: i32, tid: i32) -> u64 {
        if pid <= 0 || tid <= 0 {
            return 0;
        }
        let key = |v: &&(i32, i32, u64)| (v.0, v.1) == (pid, tid);
        if let Some(v) = self.cache.iter().find(key) {
            return v.2;
        }
        let now = clock(1);
        if self.scans.iter().any(|&(p, t)| p == pid && now < t) {
            return 0;
        }
        self.queue.clear();
        self.tids.clear();
        if let Some(off) = tid_offset() {
            ids(pid, |t| {
                self.tids.push(t);
            });
            self.scan(pid, off);
        }
        self.scans.retain(|v| v.0 != pid);
        let delay = if self.queue.is_empty() { 30 } else { 1 };
        self.scans.push((pid, now + delay * SECOND));
        self.cache.iter().find(key).map_or(0, |v| v.2)
    }
    fn record(&mut self, pid: i32, addr: u64, tid: i32) {
        if self.tids.contains(&tid) && !self.queue.contains(&addr) {
            self.queue.push(addr);
            let key = |v: &(i32, i32, u64)| (v.0, v.1) == (pid, tid);
            if let Some(e) = self.cache.find_or_push(key, (pid, tid, addr)) {
                e.2 = addr;
            }
        }
    }
    fn scan(&mut self, pid: i32, off: usize) {
        let Some(file) = File::open(pid, 0, c"maps") else {
            return;
        };
        let fill = |buf: &mut [u8]| file.read(buf);
        bpftime_attach_common::headers::<8192>(fill, |lo, hi, perms, line| {
            let Some((addr, len)) = region(lo, hi, perms, line) else {
                return false;
            };
            if copy(pid, addr, &mut self.buf[..len]) {
                for i in (0..len).step_by(16) {
                    let base = addr + i as u64;
                    let tcb = &self.buf[i..len];
                    if !is_tcb(tcb, base) {
                        continue;
                    }
                    let Some(&id) = tcb.get(off..).and_then(<[_]>::first_chunk) else {
                        break;
                    };
                    self.record(pid, base, i32::from_ne_bytes(id));
                }
            }
            false
        });
        let list = off as u64 - 16;
        let mut i = 0;
        let mut hops = 0;
        while let Some(&addr) = self.queue.get(i).filter(|_| hops < 4096) {
            i += 1;
            let mut links = [0; 16];
            if !copy(pid, addr.wrapping_add(list), &mut links) {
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
    let line = b"1000-3000 rw-p 00000000 00:00 0 [anon:worker]\n";
    let (vma, _) = bpftime_attach_common::maps::parse(line).unwrap();
    assert_eq!(region(vma.lo, vma.hi, vma.perms, line), Some((4096, 8192)));
}
