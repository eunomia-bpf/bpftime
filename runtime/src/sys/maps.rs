// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;
#[cfg(target_os = "linux")]
pub use proc_maps::*;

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

// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[inline(never)]
pub fn lines<const N: usize>(
    mut fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(&mut [u8]) -> bool,
) {
    let mut buf = [0; N];
    let mut used = 0;
    while used < N {
        let n = fill(&mut buf[used..]);
        return_if!(n == 0 || n > N - used);
        let end = used + n;
        let mut start = 0;

        // Search only the new bytes. A full window with no newline is
        // delivered as a fragment, leaving the next read the entire buffer.
        while let Some(i) = buf[used..end].iter().position(|&b| b == b'\n') {
            used += i + 1;
            return_if!(visit(&mut buf[start..used]));
            start = used;
        }

        used = end - start;
        if used == N {
            return_if!(visit(&mut buf));
            used = 0;
        } else if start != 0 && used != 0 {
            buf.copy_within(start..end, 0);
        }
    }
}

#[inline]
pub fn number(s: &[u8], base: u32) -> Option<u64> {
    return_if!(s.is_empty() || !(2..=36).contains(&base), None);
    s.iter().try_fold(0u64, |v, &b| {
        v.checked_mul(base as u64)?
            .checked_add((b as char).to_digit(base)? as u64)
    })
}

#[inline]
pub fn range(s: &[u8]) -> Option<(u64, u64)> {
    let mut parts = s.splitn(2, |&b| b == b'-');
    let (lo, hi) = (number(parts.next()?, 16)?, number(parts.next()?, 16)?);
    (lo < hi).then_some((lo, hi))
}

#[inline]
pub fn header<'a>(cols: &mut impl Iterator<Item = &'a [u8]>) -> Option<(u64, u64, [u8; 4])> {
    let (lo, hi) = range(cols.next()?)?;
    Some((lo, hi, cols.next()?.try_into().ok()?))
}

// Only the first chunk contains a header. A pathname continuation can
// itself look like a mapping, even when it starts on a read boundary.
pub fn headers<const N: usize>(
    fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(u64, u64, [u8; 4], &mut [u8]) -> bool,
) {
    let mut start = true;
    lines::<N>(fill, |line| {
        let first = core::mem::replace(&mut start, line.last() == Some(&b'\n'));
        first
            && header(&mut line.split(|&b| b == b' '))
                .is_some_and(|(lo, hi, perms)| visit(lo, hi, perms, line))
    })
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

/// Keep the descriptor alive for exactly one scan, including early returns.
#[cfg(target_os = "linux")]
pub fn reader() -> impl FnMut(&mut [u8]) -> usize {
    let fd = super::raw::OwnedFd::open(c"/proc/self/maps", 0);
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

pub type Link = (i32, (u64, u64));

/// Parse `/proc/<self|pid>/map_files/<hex_lo>-<hex_hi>`.
pub fn parse_map_file_raw(path: &[u8], self_pid: Option<u32>) -> Option<(u32, u64, u64)> {
    let mut parts = path.strip_prefix(b"/proc/")?.splitn(2, |&b| b == b'/');
    let pid = match parts.next()? {
        b"self" => self_pid?,
        p => core::str::from_utf8(p).ok()?.parse().ok()?,
    };
    let (lo, hi) = core::str::from_utf8(parts.next()?.strip_prefix(b"map_files/")?)
        .ok()?
        .split_once('-')?;
    let hex = |s: &str| {
        u64::from_str_radix(
            s.strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s),
            16,
        )
        .ok()
    };
    Some((pid, hex(lo)?, hex(hi)?))
}
pub fn parse_map_file(path: &[u8], self_pid: i32) -> Option<Link> {
    let (pid, lo, hi) = parse_map_file_raw(path, u32::try_from(self_pid).ok())?;
    i32::try_from(pid)
        .ok()
        .filter(|&p| p > 0 && lo < hi)
        .map(|p| (p, (lo, hi)))
}

/// Scan `/proc/<pid>/maps` for an exact `[lo, hi)` mapping and decode its pathname into `out`.
pub fn scan_range(
    wanted: (u64, u64),
    out: &mut [u8],
    read: impl FnMut(&mut [u8]) -> usize,
) -> Option<[u64; 3]> {
    let mut result = None;
    headers::<8192>(read, |lo, hi, _, line| {
        return_if!((lo, hi) != wanted, false);
        result = (|| {
            let (v, path) = parse(line)?;
            let start = line.len() - path.len();
            let end = line.len() - usize::from(path.ends_with(b"\r\n"));
            if end < line.len() {
                line[end - 1] = b'\n';
            }
            let bytes = decode(line.get_mut(start..end)?)?.to_bytes_with_nul();
            out.get_mut(..bytes.len())?.copy_from_slice(bytes);
            Some(v.id)
        })();
        result.is_some()
    });
    result
}

#[test]
fn split_escaped_name() {
    let mut chunks = b"0-1 r--p 0 08:01 42   /a\\012b\xff\n".chunks(3);
    let mut path = [0; 6];
    let file = scan_range((0, 1), &mut path, |buf| {
        let chunk = chunks.next().unwrap_or_default();
        buf[..chunk.len()].copy_from_slice(chunk);
        chunk.len()
    });
    assert_eq!(file, Some([42, 8, 1]));
    assert_eq!(&path, b"/a\nb\xff\0");
}

#[test]
fn maps_window_handles_short_reads_and_long_paths() {
    let mut input = [b'x'; 1610];
    let _ = [4, 1545, 1609].map(|i| input[i] = b'\n');
    let mut remaining = &input[..];
    let mut lengths = [0; 3];
    let mut line = 0;
    lines::<512>(
        |dst| {
            let n = dst.len().min(remaining.len()).min(123);
            dst[..n].copy_from_slice(&remaining[..n]);
            remaining = &remaining[n..];
            n
        },
        |part| {
            lengths[line] += part.len();
            line += usize::from(part.last() == Some(&b'\n'));
            false
        },
    );
    assert_eq!(lengths, [5, 1541, 64]);
}

#[cfg(target_os = "linux")]
pub mod proc_maps {
    use super::{
        super::raw::{id, LongPath, EXE},
        *,
    };
    use crate::Path;

    fn matcher(name: &CStr) -> impl Fn(&CStr) -> bool + '_ {
        let name = if name.is_empty() { EXE } else { name };
        let wanted = id(name);
        move |path| {
            path == name
                || path.to_bytes().rsplit(|&b| b == b'/').next() == Some(name.to_bytes())
                || wanted.is_some_and(|i| id(path) == Some(i))
        }
    }

    // A full window can end in the pathname. Keep the parsed header and
    // stream the remaining chunks into the caller's buffer. Range and offset
    // queries only need extra space for a line larger than the window.
    fn scan<T>(
        mut out: Option<(u64, u64, &mut Path)>,
        mut visit: impl FnMut(&Vma, &mut [u8]) -> Option<T>,
    ) -> Option<T> {
        let mut result = None;
        let mut large = LongPath::default();
        let visit_part = records(|v, used, bytes| {
            let complete = bytes.ends_with(b"\n");
            let path = if out.is_none() && complete && used == 0 {
                bytes
            } else {
                let buf = match &mut out {
                    Some((lo, hi, _)) if v.hi <= *lo || v.lo >= *hi => return false,
                    Some((_, _, buf)) => &mut **buf,
                    None => some_or_return!(large.get(), true),
                };
                let end = used + bytes.len();
                some_or_return!(buf.get_mut(used..end), false).copy_from_slice(bytes);
                return_if!(!complete, false);
                &mut buf[..end]
            };

            result = visit(v, path);
            result.is_some()
        });
        lines::<512>(reader(), visit_part);
        result
    }

    #[inline(never)]
    pub fn resolve(lo: u64, hi: u64, out: &mut Path) -> bool {
        let mapped = scan(Some((lo, hi, out)), |v, path| {
            Some((v.id, decode(path).and_then(id)))
        });
        matches!(mapped, Some((key, Some([ino, major, minor])))
            if key == [ino, major, minor] || key == [0, major, minor])
    }

    pub fn ranges(name: &CStr, addr: Option<usize>) -> usize {
        let matches = matcher(name);
        let (mut start, mut end) = (u64::MAX, 0);
        scan(None, |v, path| {
            return_if!(v.perms[0] != b'r' || !path.starts_with(b"/"), None);
            return_if!(addr.is_some_and(|a| !v.has(a, 1)), None);

            // Range lookup historically consumes only the first pathname token.
            if let Some(end) = path.iter_mut().find(|b| b.is_ascii_whitespace()) {
                *end = 0;
            }
            if CStr::from_bytes_until_nul(path).is_ok_and(&matches) {
                start = start.min(v.lo);
                end = end.max(v.hi);
                return addr;
            }
            None
        });
        end.saturating_sub(start) as usize
    }

    pub fn offset(name: &CStr, off: usize) -> Option<usize> {
        let target = if name.is_empty() { EXE } else { name };
        let wanted = id(target);
        let result = scan(None, |v, path| {
            let delta = (off as u64).checked_sub(v.offset)?;
            return_if!(v.perms[2] != b'x' || delta >= v.hi - v.lo, None);

            let path = decode(path)?;
            let hit = path == target || wanted.is_some_and(|i| i == v.id || Some(i) == id(path));
            hit.then_some((v.lo + delta) as usize)
        });
        // Base-relative fallback must reject overflow and holes between VMAs.
        result.or_else(|| {
            let base = image(target, None);
            let addr = base.checked_add(off)?;
            (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
        })
    }

    // An empty module names the executable.
    pub fn image(name: &CStr, symbol: Option<&CStr>) -> usize {
        let matches = matcher(name);
        scan(None, |v, bytes| {
            return_if!(v.offset != 0 || v.perms[0] != b'r', None);
            let path = decode(bytes)?;
            return_if!(!matches(path), None);
            let base = v.lo as usize;
            symbol
                .map_or(Some(base), |key| super::super::raw::symbol(path, base, key))
                .filter(|&pc| pc != 0)
        })
        .unwrap_or(0)
    }

    #[test]
    fn text_vma() {
        let pc = text_vma as *const () as u64;
        let mut found = false;
        scan(None, |v, _| {
            found = (v.lo..v.hi).contains(&pc) && v.perms.get(2) == Some(&b'x');
            found.then_some(())
        });
        assert!(found);
    }
}
