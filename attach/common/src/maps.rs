// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;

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

fn number(s: &[u8], radix: u32) -> Option<u64> {
    u64::from_str_radix(core::str::from_utf8(s).ok()?, radix).ok()
}

/// Return the mapping and its raw pathname (possibly empty).
pub fn parse(line: &[u8]) -> Option<(Vma, &[u8])> {
    let mut cols = line.splitn(6, |&b| b == b' ');
    let mut range = cols.next()?.split(|&b| b == b'-');
    let perms = cols.next()?.try_into().ok()?;
    let offset = number(cols.next()?, 16)?;
    let mut dev = cols.next()?.split(|&b| b == b':');
    let inode = number(cols.next()?, 10)?;
    let v = Vma {
        lo: number(range.next()?, 16)?,
        hi: number(range.next()?, 16)?,
        offset,
        perms,
        id: [inode, number(dev.next()?, 16)?, number(dev.next()?, 16)?],
    };
    let tail = cols.next()?;
    let pos = tail.iter().position(|&b| b != b' ').unwrap_or(tail.len());
    (v.lo < v.hi).then_some((v, tail.get(pos..)?))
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
