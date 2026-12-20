// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{exe, id, lines, lookup, CStr, Id, Path};

pub fn matches(path: &CStr, name: &CStr) -> bool {
    path == name
        || path.to_bytes().rsplit(|&b| b == b'/').next() == Some(name.to_bytes())
        || id(name).is_some_and(|wanted| id(path) == Some(wanted))
}

struct Vma<'a> {
    lo: u64,
    hi: u64,
    offset: u64,
    perms: &'a [u8],
    id: Id,
    path: &'a mut [u8],
}

fn number(s: &[u8], radix: u32) -> Option<u64> {
    u64::from_str_radix(core::str::from_utf8(s).ok()?, radix).ok()
}

fn parse(line: &mut [u8]) -> Option<Vma<'_>> {
    let mut cols = line.splitn_mut(6, |&b| b == b' ');
    let mut range = cols.next()?.split(|&b| b == b'-');
    let lo = number(range.next()?, 16)?;
    let hi = number(range.next()?, 16)?;
    let perms = cols.next()?;
    let offset = number(cols.next()?, 16)?;
    let mut dev = cols.next()?.split(|&b| b == b':');
    let inode = number(cols.next()?, 10)?;
    let tail = cols.next()?;
    let pos = tail.iter().position(|&b| b != b' ')?;
    Some(Vma {
        lo,
        hi,
        offset,
        perms,
        id: [inode, number(dev.next()?, 16)?, number(dev.next()?, 16)?],
        path: tail.get_mut(pos..)?,
    })
}

fn decode(path: &mut [u8]) -> Option<&CStr> {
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

fn scan(mut visit: impl FnMut(Vma) -> bool) {
    lines(|line| parse(line).is_some_and(&mut visit))
}

pub fn resolve(lo: u64, hi: u64, out: &mut Path) -> bool {
    let mut found = false;
    scan(|v| {
        if v.hi <= lo || v.lo >= hi {
            return false;
        }
        if let Some(path) = decode(v.path) {
            let bytes = path.to_bytes_with_nul();
            if let (Some([ino, major, minor]), Some(dst)) = (id(path), out.get_mut(..bytes.len())) {
                found = v.id == [ino, major, minor] || v.id == [0, major, minor];
                dst.copy_from_slice(bytes);
            }
        }
        true
    });
    found
}

pub fn ranges(name: &CStr, addr: Option<usize>) -> usize {
    let mut buf = [0; 4096];
    let target = if name.is_empty() { exe(&mut buf) } else { name };
    let (mut start, mut end) = (u64::MAX, 0);
    scan(|v| {
        if !v.perms.starts_with(b"r")
            || !v.path.starts_with(b"/")
            || addr.is_some_and(|a| !(v.lo..v.hi).contains(&(a as u64)))
        {
            return false;
        }
        // Range lookup historically consumes only the first pathname token.
        if let Some(end) = v.path.iter_mut().find(|b| b.is_ascii_whitespace()) {
            *end = 0;
        }
        if CStr::from_bytes_until_nul(v.path).is_ok_and(|p| matches(p, target)) {
            start = start.min(v.lo);
            end = end.max(v.hi);
            return addr.is_some();
        }
        false
    });
    end.saturating_sub(start) as usize
}

pub fn offset(name: &CStr, off: usize) -> Option<usize> {
    let mut buf = [0; 4096];
    let main = exe(&mut buf);
    let target = if name.is_empty() || id(name).is_some_and(|i| Some(i) == id(main)) {
        main
    } else {
        name
    };
    let wanted = id(target);
    let mut result = None;
    scan(|v| {
        let Some(delta) = (off as u64).checked_sub(v.offset) else {
            return false;
        };
        if v.perms.get(2) != Some(&b'x') || delta >= v.hi.saturating_sub(v.lo) {
            return false;
        }
        if let Some(p) = decode(v.path) {
            if p == target || wanted.is_some_and(|i| i == v.id || Some(i) == id(p)) {
                result = Some((v.lo + delta) as usize);
                return true;
            }
        }
        false
    });
    // Base-relative fallback must reject overflow and holes between VMAs.
    result.or_else(|| {
        let base = lookup(target, None);
        let addr = base.checked_add(off)?;
        (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
    })
}

#[test]
fn text_vma() {
    let pc = text_vma as *const () as u64;
    let mut found = false;
    scan(|v| {
        found = (v.lo..v.hi).contains(&pc) && v.perms.get(2) == Some(&b'x');
        found
    });
    assert!(found);
}
