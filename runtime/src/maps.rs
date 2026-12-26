// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;

pub type File = [u64; 3]; // inode, major, minor as parsed from /proc/<pid>/maps
pub type Link = (i32, (u64, u64));

fn split(s: &[u8], sep: u8) -> Option<(&[u8], &[u8])> {
    let i = s.iter().position(|&b| b == sep)?;
    Some((&s[..i], &s[i + 1..]))
}

// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[inline(never)]
pub fn lines<const N: usize>(
    mut fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(&mut [u8]) -> bool,
) {
    let (mut buf, mut used) = ([0; N], 0);
    while used < N {
        let n = fill(&mut buf[used..]);
        return_if!(n == 0 || n > N - used);
        let (end, mut start) = (used + n, 0);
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
pub fn decimal(bytes: &[u8]) -> Option<usize> {
    number(bytes, 10)?.try_into().ok()
}
pub fn range(s: &[u8]) -> Option<(u64, u64)> {
    let (a, b) = split(s, b'-')?;
    let (lo, hi) = (number(a, 16)?, number(b, 16)?);
    (lo < hi).then_some((lo, hi))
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
        let mut cols = line.split(|&b| b == b' ');
        let hdr = (|| Some((range(cols.next()?)?, cols.next()?.try_into().ok()?)))();
        first && hdr.is_some_and(|((lo, hi), perms)| visit(lo, hi, perms, line))
    })
}

pub struct Vma {
    pub lo: u64,
    pub hi: u64,
    pub offset: u64,
    pub perms: [u8; 4],
    pub id: File,
}

/// Only the first three permission bytes determine the Linux protection flags.
pub fn prot([r, w, x, _]: [u8; 4]) -> i32 {
    i32::from(r == b'r') | (i32::from(w == b'w') << 1) | (i32::from(x == b'x') << 2)
}

impl Vma {
    pub fn has(&self, addr: usize, size: usize) -> bool {
        let a = addr as u64;
        (self.lo..self.hi).contains(&a) && size as u64 <= self.hi - a
    }
}

/// Return the mapping and its raw pathname (possibly empty).
pub fn parse(line: &[u8]) -> Option<(Vma, &[u8])> {
    let mut cols = line.splitn(6, |&b| b == b' ');
    let ((lo, hi), perms) = (range(cols.next()?)?, cols.next()?.try_into().ok()?);
    let offset = number(cols.next()?, 16)?;
    let (maj, min) = split(cols.next()?, b':')?;
    let id = [
        number(cols.next()?, 10)?,
        number(maj, 16)?,
        number(min, 16)?,
    ];
    let tail = cols.next()?;
    let pos = tail.iter().position(|&b| b != b' ').unwrap_or(tail.len());
    Some((
        Vma {
            lo,
            hi,
            offset,
            perms,
            id,
        },
        tail.get(pos..)?,
    ))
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
    let (addr, mut first, mut last) = (addr as u64, None, 0);
    let mut end = addr;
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
            None => parse(chunk).map_or((None, 0, 0), |(v, p)| (Some(v), 0, chunk.len() - p.len())),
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
    let trimmed = path.strip_suffix(b"\n")?;
    let len = trimmed.strip_suffix(b"\r").unwrap_or(trimmed).len();
    let (mut src, mut dst) = (0, 0);
    while src < len {
        let b = path[src];
        src += 1;
        path[dst] = if b == b'\\' {
            path.get(src..src + 3)
                .and_then(|s| number(s, 8))
                .map_or(b, |v| {
                    src += 3;
                    v as u8
                })
        } else {
            b
        };
        dst += 1;
    }
    path[dst] = 0;
    let s = CStr::from_bytes_until_nul(path).ok()?;
    (s.to_bytes().starts_with(b"/") && !s.to_bytes().ends_with(b" (deleted)")).then_some(s)
}
// Parse a `module:symbol` or decimal address target into a resolved runtime address.
pub fn parse_target(
    arg: &CStr,
    path: &mut [u8],
    resolve: impl FnOnce(&mut [u8], &CStr) -> Result<usize, i32>,
) -> Result<usize, i32> {
    let bytes = arg.to_bytes();
    let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
        return decimal(bytes).ok_or(-22);
    };
    return_if!(i >= 4096 || i + 1 == bytes.len(), Err(-22));
    let module = path.get_mut(..=i).ok_or(-22)?;
    module[..i].copy_from_slice(&bytes[..i]);
    module[i] = 0;
    let addr = resolve(path, &arg[i + 1..])?;
    (addr != 0).then_some(addr).ok_or(-2)
}
// Parse `/proc/<pid|self>/map_files/<lo>-<hi>` into `(pid, lo, hi)`.
pub fn map_file(path: &[u8], self_pid: Option<u32>, hex_prefix: bool) -> Option<(u32, u64, u64)> {
    let (p, rest) = split(path.strip_prefix(b"/proc/")?, b'/')?;
    let pid = if p == b"self" {
        self_pid?
    } else {
        number(p, 10)?.try_into().ok()?
    };
    let (a, b) = split(rest.strip_prefix(b"map_files/")?, b'-')?;
    let hex = |s: &[u8]| {
        let p = hex_prefix
            .then(|| s.strip_prefix(b"0x").or_else(|| s.strip_prefix(b"0X")))
            .flatten();
        number(p.unwrap_or(s), 16)
    };
    Some((pid, hex(a)?, hex(b)?))
}
// Resolve a `/proc/<pid>/map_files/<lo>-<hi>` link target for this process.
pub fn link(path: &[u8]) -> Option<Link> {
    let (pid, lo, hi) = map_file(path, u32::try_from(crate::sys::os::getpid()).ok(), false)?;
    let pid = i32::try_from(pid).ok()?;
    (pid > 0 && lo < hi).then_some((pid, (lo, hi)))
}

// Keep filenames as bytes, including embedded spaces and non-UTF-8 names.
pub fn scan_range(
    want: (u64, u64),
    out: &mut [u8],
    read: impl FnMut(&mut [u8]) -> usize,
) -> Option<File> {
    let mut res = None;
    lines::<8192>(
        read,
        records(|v, used, bytes| {
            return_if!(used != 0 || (v.lo, v.hi) != want, false);
            res = decode(bytes).and_then(|s| {
                let b = s.to_bytes_with_nul();
                out.get_mut(..b.len())?.copy_from_slice(b);
                Some(v.id)
            });
            res.is_some()
        }),
    );
    res
}

#[cfg(target_os = "linux")]
mod proc_maps {
    use super::*;
    use crate::sys::linux::{id, LongPath, OwnedFd, EXE};
    use crate::Path;

    /// Keep the descriptor alive for exactly one scan, including early returns.
    pub fn reader() -> impl FnMut(&mut [u8]) -> usize {
        let fd = OwnedFd::open(c"/proc/self/maps", 0);
        move |buf| fd.as_ref().map_or(0, |f| f.read(buf))
    }
    fn matcher(name: &CStr) -> impl Fn(&CStr) -> bool + '_ {
        let name = if name.is_empty() { EXE } else { name };
        let wanted = id(name);
        move |p| {
            p == name
                || p.to_bytes().rsplit(|&b| b == b'/').next() == Some(name.to_bytes())
                || wanted.is_some_and(|i| id(p) == Some(i))
        }
    }

    // A full window can end in the pathname. Keep the parsed header and
    // stream the remaining chunks into the caller's buffer. Range and offset
    // queries only need extra space for a line larger than the window.
    fn scan<T>(
        mut out: Option<(u64, u64, &mut Path)>,
        mut visit: impl FnMut(&Vma, &mut [u8]) -> Option<T>,
    ) -> Option<T> {
        let (mut res, mut large) = (None, LongPath::default());
        lines::<512>(
            reader(),
            records(|v, used, bytes| {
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
                res = visit(v, path);
                res.is_some()
            }),
        );
        res
    }

    #[inline(never)]
    // Verify a mapping's device/inode identity against `/proc/self/maps`.
    pub fn resolve(lo: u64, hi: u64, out: &mut Path) -> bool {
        let m = scan(Some((lo, hi, out)), |v, path| {
            Some((v.id, decode(path).and_then(id)))
        });
        matches!(m, Some((k, Some([ino, a, b]))) if k == [ino, a, b] || k == [0, a, b])
    }
    // Return the total readable span covering `name`, or check whether `addr` falls inside it.
    pub fn ranges(name: &CStr, addr: Option<usize>) -> usize {
        let (matches, mut lo, mut hi) = (matcher(name), u64::MAX, 0);
        scan(None, |v, path| {
            return_if!(
                v.perms[0] != b'r' || !path.starts_with(b"/") || addr.is_some_and(|a| !v.has(a, 1)),
                None
            );
            // Range lookup historically consumes only the first pathname token.
            if let Some(end) = path.iter_mut().find(|b| b.is_ascii_whitespace()) {
                *end = 0;
            }
            if CStr::from_bytes_until_nul(path).is_ok_and(&matches) {
                (lo, hi) = (lo.min(v.lo), hi.max(v.hi));
                return addr;
            }
            None
        });
        hi.saturating_sub(lo) as usize
    }
    pub fn offset(name: &CStr, off: usize) -> Option<usize> {
        let target = if name.is_empty() { EXE } else { name };
        let wanted = id(target);
        scan(None, |v, path| {
            let delta = (off as u64).checked_sub(v.offset)?;
            return_if!(v.perms[2] != b'x' || delta >= v.hi - v.lo, None);
            let path = decode(path)?;
            let hit = path == target || wanted.is_some_and(|i| i == v.id || Some(i) == id(path));
            hit.then_some((v.lo + delta) as usize)
        })
        // Base-relative fallback must reject overflow and holes between VMAs.
        .or_else(|| {
            let base = image(target, None);
            let addr = base.checked_add(off)?;
            (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
        })
    }

    // An empty module names the executable.
    pub fn image(name: &CStr, sym: Option<&CStr>) -> usize {
        let matches = matcher(name);
        scan(None, |v, bytes| {
            return_if!(v.offset != 0 || v.perms[0] != b'r', None);
            let path = decode(bytes)?;
            return_if!(!matches(path), None);
            let base = v.lo as usize;
            sym.map_or(Some(base), |k| crate::elf::symbol(path, base, k))
                .filter(|&pc| pc != 0)
        })
        .unwrap_or(0)
    }

    #[test]
    fn text_vma() {
        let (pc, mut found) = (text_vma as *const () as u64, false);
        scan(None, |v, _| {
            found = (v.lo..v.hi).contains(&pc) && v.perms.get(2) == Some(&b'x');
            found.then_some(())
        });
        assert!(found);
    }
}

#[cfg(target_os = "linux")]
pub use proc_maps::*;

#[test]
fn maps_window_handles_short_reads_and_long_paths() {
    let mut input = [b'x'; 1610];
    let _ = [4, 1545, 1609].map(|i| input[i] = b'\n');
    let (mut rem, mut lens, mut line) = (&input[..], [0; 3], 0);
    lines::<512>(
        |dst| {
            let n = dst.len().min(rem.len()).min(123);
            dst[..n].copy_from_slice(&rem[..n]);
            rem = &rem[n..];
            n
        },
        |part| {
            lens[line] += part.len();
            line += usize::from(part.last() == Some(&b'\n'));
            false
        },
    );
    assert_eq!(lens, [5, 1541, 64]);
}

#[test]
fn split_escaped_name() {
    let (mut chunks, mut path) = (b"0-1 r--p 0 08:01 42   /a\\012b\xff\n".chunks(3), [0; 6]);
    let file = scan_range((0, 1), &mut path, |buf| {
        let c = chunks.next().unwrap_or_default();
        buf[..c.len()].copy_from_slice(c);
        c.len()
    });
    assert_eq!(file, Some([42, 8, 1]));
    assert_eq!(&path, b"/a\nb\xff\0");
}

#[cfg(target_os = "linux")]
pub fn uprobe_mapped(name: &CStr, allow_self: bool) -> bool {
    return_if!(name.is_empty(), true);
    let pid = crate::linux::getpid() as u32;
    let Some((mpid, lo, hi)) = map_file(name.to_bytes(), allow_self.then_some(pid), true) else {
        return image(name, None) != 0;
    };
    crate::linux::LongPath::default()
        .get()
        .and_then(|p| {
            (mpid == pid && lo < hi && resolve(lo, hi, p))
                .then(|| CStr::from_bytes_until_nul(p).ok())
                .flatten()
        })
        .is_some_and(|p| image(p, None) != 0)
}

#[cfg(target_os = "linux")]
pub fn uprobe_parse(arg: &CStr, allow_sym: bool) -> Result<usize, i32> {
    let (mut small, mut large) = ([0; 256], crate::linux::LongPath::default());
    let short = arg.count_bytes() < small.len() && !arg.to_bytes().starts_with(b"/proc/");
    let buf: &mut [u8] = if short {
        &mut small
    } else {
        large.get().ok_or(-12)?
    };
    let pid = crate::linux::getpid() as u32;
    parse_target(arg, buf, |path, key| {
        let mut module = CStr::from_bytes_until_nul(path).map_err(|_| -22)?;
        if let Some((mpid, lo, hi)) = map_file(module.to_bytes(), allow_sym.then_some(pid), true) {
            let b: &mut crate::Path = path.try_into().map_err(|_| -22)?;
            module = (mpid == pid && lo < hi && resolve(lo, hi, b))
                .then(|| CStr::from_bytes_until_nul(b).ok())
                .flatten()
                .ok_or(-2)?;
        }
        if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
            offset(module, decimal(key.to_bytes()).ok_or(-22)?).ok_or(-2)
        } else if allow_sym {
            Ok(image(module, Some(key)))
        } else {
            Err(-22)
        }
    })
}
