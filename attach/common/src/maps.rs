// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#[cfg(target_os = "linux")]
pub use super::proc_maps::*;
use core::ffi::CStr;

pub struct Vma {
    pub lo: u64,
    pub hi: u64,
    pub offset: u64,
    pub perms: [u8; 4],
    pub id: [u64; 3],
}

/// Only the first three permission bytes determine the Linux protection flags.
pub fn prot([r, w, x, _]: [u8; 4]) -> i32 {
    i32::from(r == b'r') | (i32::from(w == b'w') << 1) | (i32::from(x == b'x') << 2)
}

impl Vma {
    pub fn has(&self, addr: usize, size: usize) -> bool {
        let addr = addr as u64;
        (self.lo..self.hi).contains(&addr) && size as u64 <= self.hi - addr
    }
}

pub use super::headers::{header, headers, number, range};

/// Return the mapping and its raw pathname (possibly empty).
pub fn parse(line: &[u8]) -> Option<(Vma, &[u8])> {
    let mut cols = line.splitn(6, |&b| b == b' ');
    let (lo, hi, perms) = header(&mut cols)?;
    let offset = number(cols.next()?, 16)?;
    let mut dev = cols.next()?.split(|&b| b == b':');
    let inode = number(cols.next()?, 10)?;
    let v = Vma {
        lo,
        hi,
        offset,
        perms,
        id: [inode, number(dev.next()?, 16)?, number(dev.next()?, 16)?],
    };
    let tail = cols.next()?;
    let pos = tail.iter().position(|&b| b != b' ').unwrap_or(tail.len());
    Some((v, tail.get(pos..)?))
}

/// Keep the descriptor alive for exactly one scan, including early returns.
#[cfg(target_os = "linux")]
pub fn reader() -> impl FnMut(&mut [u8]) -> usize {
    let fd = crate::linux::OwnedFd::open(c"/proc/self/maps", 0);
    move |buf| fd.as_ref().map_or(0, |file| file.read(buf))
}

/// Return the contiguous readable length from addr and the first and last
/// permissions seen. Stop once need bytes are covered or a hole or unreadable
/// mapping intervenes. A four-byte fetch can touch at most two pages with
/// different write/execute bits. A one-byte query stays in the original mapping.
pub fn readable(
    addr: usize,
    need: u64,
    fill: impl FnMut(&mut [u8]) -> usize,
) -> Option<([i32; 2], usize)> {
    let addr = addr as u64;
    let (mut first, mut last, mut end) = (None, 0, addr);
    headers::<512>(fill, |lo, hi, perms, _| {
        return_if!(hi <= end, false);
        return_if!(lo > end, true);
        last = prot(perms);
        first.get_or_insert(last);
        return_if!(perms[0] != b'r', true);
        end = hi;
        end - addr >= need
    });
    Some(([first?, last], (end - addr) as usize))
}

/// Parse each header once. Pass the pathname offset and fragment, including
/// the final newline, so callers can either collect or compare it in place.
pub fn records(
    mut visit: impl FnMut(&Vma, usize, &mut [u8]) -> bool,
) -> impl FnMut(&mut [u8]) -> bool {
    let mut pending = None;
    move |chunk| {
        let complete = chunk.ends_with(b"\n");
        // A bad header invalidates the entire record. A later chunk can
        // look like a valid header even though it is still part of the path.
        let (v, used, start) = match pending.take() {
            Some((v, used)) => (v, used, 0),
            None => match parse(chunk) {
                Some((v, path)) => (Some(v), 0, chunk.len() - path.len()),
                None => (None, 0, 0),
            },
        };

        let bytes = &mut chunk[start..];
        let stop = v.as_ref().is_some_and(|v| visit(v, used, bytes));
        pending = (!complete).then_some((v, used + bytes.len()));
        stop
    }
}

/// Find the mapping containing an address in a maps snapshot.
pub fn find(data: &[u8], addr: usize) -> Option<(Vma, &[u8])> {
    data.split(|&b| b == b'\n')
        .filter_map(parse)
        .find(|(v, _)| v.has(addr, 1))
}

/// Decode an absolute, newline-terminated maps pathname in place.
pub fn decode(path: &mut [u8]) -> Option<&CStr> {
    let len = path.strip_suffix(b"\n")?.len();
    let (mut src, mut dst) = (0, 0);
    while src < len {
        let byte = path[src];
        src += 1;
        path[dst] = byte;
        if byte == b'\\' {
            if let Some(v) = path.get(src..src + 3).and_then(|s| number(s, 8)) {
                path[dst] = v as u8;
                src += 3;
            }
        }
        dst += 1;
    }
    path[dst] = 0;
    let s = CStr::from_bytes_until_nul(path).ok()?;
    (s.to_bytes().starts_with(b"/") && !s.to_bytes().ends_with(b" (deleted)")).then_some(s)
}
