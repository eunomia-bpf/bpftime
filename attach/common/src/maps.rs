// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#[path = "headers.rs"]
pub(super) mod headers;
use core::ffi::CStr;
use headers::{header, number};

pub struct Vma {
    pub lo: u64,
    pub hi: u64,
    pub offset: u64,
    pub perms: [u8; 4],
    pub id: [u64; 3],
}

impl Vma {
    pub fn has(&self, addr: usize, size: usize) -> bool {
        let addr = addr as u64;
        (self.lo..self.hi).contains(&addr) && size as u64 <= self.hi - addr
    }
}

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

pub(super) fn decode(path: &mut [u8]) -> Option<&CStr> {
    let (mut i, mut n) = (0, 0);
    while i < path.len() {
        let mut b = *path.get(i)?;
        if b == b'\\' && path.get(i + 1) != Some(&b'+') {
            if let Some(v) = path.get(i + 1..i + 4).and_then(|s| number(s, 8)) {
                b = v as u8;
                i += 3;
            }
        }
        *path.get_mut(n)? = b;
        n += 1;
        i += 1;
    }
    *path.get_mut(n.checked_sub(1)?)? = 0;
    let s = CStr::from_bytes_until_nul(path).ok()?;
    (s.to_bytes().starts_with(b"/") && !s.to_bytes().ends_with(b" (deleted)")).then_some(s)
}
