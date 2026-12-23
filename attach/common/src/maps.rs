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

impl Vma {
    pub fn prot(&self) -> i32 {
        i32::from(self.perms[0] == b'r')
            | (i32::from(self.perms[1] == b'w') << 1)
            | (i32::from(self.perms[2] == b'x') << 2)
    }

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

/// Find the mapping containing an address in a maps snapshot.
pub fn find(data: &[u8], addr: usize) -> Option<(Vma, &[u8])> {
    data.split(|&b| b == b'\n')
        .filter_map(parse)
        .find(|(v, _)| v.has(addr, 1))
}

/// Decode an absolute, newline-terminated maps pathname in place.
pub fn decode(path: &mut [u8]) -> Option<&CStr> {
    path.strip_suffix(b"\n")?;
    let (mut i, mut n) = (0, 0);
    while i < path.len() {
        let mut b = *path.get(i)?;
        if b == b'\\' {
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
