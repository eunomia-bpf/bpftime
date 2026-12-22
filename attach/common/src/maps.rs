// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{linux::id, read_maps, Id, LongPath, Path};
use core::ffi::CStr;

const EXE: &CStr = c"/proc/self/exe";

pub fn matches(path: &CStr, name: &CStr) -> bool {
    path == name
        || path.to_bytes().rsplit(|&b| b == b'/').next() == Some(name.to_bytes())
        || id(name).is_some_and(|wanted| id(path) == Some(wanted))
}

struct Vma {
    lo: u64,
    hi: u64,
    offset: u64,
    perms: [u8; 4],
    id: Id,
}

fn number(s: &[u8], radix: u32) -> Option<u64> {
    u64::from_str_radix(core::str::from_utf8(s).ok()?, radix).ok()
}

fn parse(line: &mut [u8]) -> Option<(Vma, &mut [u8])> {
    let mut cols = line.splitn_mut(6, |&b| b == b' ');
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
    let pos = tail.iter().position(|&b| b != b' ')?;
    Some((v, tail.get_mut(pos..)?))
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

// A full window can end in the pathname. Keep the parsed header and
// stream the remaining chunks into the caller's buffer. Range and offset
// queries only need extra space for a line larger than the window.
fn scan(mut out: Option<(u64, u64, &mut Path)>, mut visit: impl FnMut(&Vma, &mut [u8]) -> bool) {
    let mut large = LongPath::default();
    let mut pending = None;
    read_maps::<512>(|chunk| {
        let complete = chunk.last() == Some(&b'\n');
        let (v, bytes, used) = match pending.take() {
            Some((v, n)) => (v, chunk, n),
            None => match parse(chunk) {
                Some((v, path)) => (v, path, 0),
                None => return false,
            },
        };
        let buf = match &mut out {
            Some((lo, hi, _)) if v.hi <= *lo || v.lo >= *hi => {
                pending = (!complete).then_some((v, 0));
                return false;
            }
            Some((_, _, buf)) => &mut **buf,
            None if complete && used == 0 => return visit(&v, bytes),
            None => {
                let Some(buf) = large.get() else { return true };
                buf
            }
        };
        let end = used + bytes.len();
        if let Some(dst) = buf.get_mut(used..end) {
            dst.copy_from_slice(bytes);
        }
        if complete {
            return buf.get_mut(..end).is_some_and(|path| visit(&v, path));
        }
        pending = Some((v, end));
        false
    })
}

#[inline(never)]
pub fn resolve(lo: u64, hi: u64, out: &mut Path) -> bool {
    let mut found = false;
    scan(Some((lo, hi, out)), |v, path| {
        if let Some([ino, major, minor]) = decode(path).and_then(id) {
            found = v.id == [ino, major, minor] || v.id == [0, major, minor];
        }
        true
    });
    found
}

pub fn ranges(name: &CStr, addr: Option<usize>) -> usize {
    let target = if name.is_empty() { EXE } else { name };
    let (mut start, mut end) = (u64::MAX, 0);
    scan(None, |v, path| {
        if v.perms[0] != b'r'
            || !path.starts_with(b"/")
            || addr.is_some_and(|a| !(v.lo..v.hi).contains(&(a as u64)))
        {
            return false;
        }
        // Range lookup historically consumes only the first pathname token.
        if let Some(end) = path.iter_mut().find(|b| b.is_ascii_whitespace()) {
            *end = 0;
        }
        if CStr::from_bytes_until_nul(path).is_ok_and(|p| matches(p, target)) {
            start = start.min(v.lo);
            end = end.max(v.hi);
            return addr.is_some();
        }
        false
    });
    end.saturating_sub(start) as usize
}

pub fn offset(name: &CStr, off: usize, lookup: fn(&CStr, bool) -> usize) -> Option<usize> {
    let target = if name.is_empty() { EXE } else { name };
    let wanted = id(target);
    let mut result = None;
    scan(None, |v, path| {
        let Some(delta) = (off as u64).checked_sub(v.offset) else {
            return false;
        };
        if v.perms[2] != b'x' || delta >= v.hi.saturating_sub(v.lo) {
            return false;
        }
        if let Some(p) = decode(path) {
            if p == target || wanted.is_some_and(|i| i == v.id || Some(i) == id(p)) {
                result = Some((v.lo + delta) as usize);
                return true;
            }
        }
        false
    });
    // Base-relative fallback must reject overflow and holes between VMAs.
    result.or_else(|| {
        let base = lookup(target, false);
        let addr = base.checked_add(off)?;
        (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
    })
}

pub fn image(name: &CStr, mut visit: impl FnMut(&CStr, usize) -> bool) {
    scan(None, |v, bytes| {
        if v.offset != 0 || v.perms[0] != b'r' {
            return false;
        }
        decode(bytes).is_some_and(|path| {
            (name.is_empty() || matches(path, name)) && visit(path, v.lo as usize)
        })
    });
}

#[test]
fn text_vma() {
    let pc = text_vma as *const () as u64;
    let mut found = false;
    scan(None, |v, _| {
        found = (v.lo..v.hi).contains(&pc) && v.perms.get(2) == Some(&b'x');
        found
    });
    assert!(found);
}
