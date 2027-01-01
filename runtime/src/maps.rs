// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;

pub type File = [u64; 3]; // inode, major, minor as parsed from /proc/<pid>/maps
pub type Link = (i32, (u64, u64));

fn split(s: &[u8], sep: u8) -> Option<(&[u8], &[u8])> {
    let i = s.iter().position(|&b| b == sep)?;
    Some((&s[..i], &s[i + 1..]))
}

/// Concatenate byte slices into `buf` with a trailing NUL, returning written length.
pub fn join(buf: &mut [u8], parts: &[&[u8]]) -> Option<usize> {
    parts.iter().try_fold(0usize, |at, p| {
        let end = at.checked_add(p.len())?;
        *buf.get_mut(end)? = 0;
        buf.get_mut(at..end)?.copy_from_slice(p);
        Some(end)
    })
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
        let n = fill(some_or_return!(buf.get_mut(used..)));
        return_if!(n == 0 || n > N - used);
        let (end, mut start) = (used + n, 0);
        // Search only new bytes; a full window without '\n' is delivered as a fragment.
        while let Some(i) = buf
            .get(used..end)
            .and_then(|s| s.iter().position(|&b| b == b'\n'))
        {
            used += i + 1;
            return_if!(visit(some_or_return!(buf.get_mut(start..used))));
            start = used;
        }
        used = end - start;
        if used == N {
            return_if!(visit(&mut buf));
            used = 0;
        } else if start != 0 && used != 0 {
            for idx in 0..used {
                let Some(&byte) = buf.get(start + idx) else {
                    return;
                };
                if let Some(slot) = buf.get_mut(idx) {
                    *slot = byte;
                }
            }
        }
    }
}

#[inline]
pub fn number(s: &[u8], base: u32) -> Option<u64> {
    return_if!(s.is_empty() || !(2..=36).contains(&base), None);
    s.iter().try_fold(0u64, |v, &b| {
        let d = (b as char).to_digit(base)? as u64;
        v.checked_mul(base as u64)?.checked_add(d)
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
fn write_decimal(mut value: u64, negative: bool, out: &mut [u8; 24]) -> &[u8] {
    let mut pos = out.len();
    loop {
        pos = pos.saturating_sub(1);
        *some_or_return!(out.get_mut(pos), &[]) = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    if negative {
        pos = pos.saturating_sub(1);
        *some_or_return!(out.get_mut(pos), &[]) = b'-';
    }
    out.get(pos..).unwrap_or(&[])
}
pub fn decimal_u64(value: u64, out: &mut [u8; 24]) -> &[u8] {
    write_decimal(value, false, out)
}
pub fn decimal_i64(value: i64, out: &mut [u8; 24]) -> &[u8] {
    write_decimal(value.unsigned_abs(), value < 0, out)
}

// Only the first chunk contains a header; pathname continuations can resemble headers.
pub fn headers<const N: usize>(
    fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(u64, u64, [u8; 4], &mut [u8]) -> bool,
) {
    let mut start = true;
    lines::<N>(fill, |l| {
        let first = core::mem::replace(&mut start, l.ends_with(b"\n"));
        let mut c = l.split(|&b| b == b' ');
        let r = c.next().and_then(range);
        let p = c.next().and_then(|s| s.try_into().ok());
        first && r.zip(p).is_some_and(|((lo, hi), p)| visit(lo, hi, p, l))
    });
}

record! { Vma { lo: u64, hi: u64, offset: u64, perms: [u8; 4], id: File } }
impl Vma {
    pub fn has(&self, addr: usize, size: usize) -> bool {
        let a = addr as u64;
        (self.lo..self.hi).contains(&a) && size as u64 <= self.hi - a
    }
}

/// Only the first three permission bytes determine the Linux protection flags.
pub fn prot([r, w, x, _]: [u8; 4]) -> i32 {
    i32::from(r == b'r') | (i32::from(w == b'w') << 1) | (i32::from(x == b'x') << 2)
}

/// Return the mapping and its raw pathname (possibly empty).
pub fn parse(line: &[u8]) -> Option<(Vma, &[u8])> {
    let mut c = line.splitn(6, |&b| b == b' ');
    let ((lo, hi), perms) = (range(c.next()?)?, c.next()?.try_into().ok()?);
    let (offset, (maj, min)) = (number(c.next()?, 16)?, split(c.next()?, b':')?);
    let id = [number(c.next()?, 10)?, number(maj, 16)?, number(min, 16)?];
    let tail = c.next()?;
    let pos = tail.iter().position(|&b| b != b' ').unwrap_or(tail.len());
    let vma = Vma {
        lo,
        hi,
        offset,
        perms,
        id,
    };
    Some((vma, tail.get(pos..)?))
}

/// Return the contiguous readable length from addr and the first and last
/// permissions seen, stopping at need bytes, a hole, or an unreadable mapping.
pub fn readable(a: usize, n: u64, f: impl FnMut(&mut [u8]) -> usize) -> Option<([i32; 2], usize)> {
    let (addr, mut end, mut first, mut last) = (a as u64, a as u64, None, 0);
    headers::<512>(f, |lo, hi, perms, _| {
        return_if!(hi <= end, false);
        return_if!(lo > end, true);
        last = prot(perms);
        first.get_or_insert(last);
        return_if!(perms[0] != b'r', true);
        end = hi;
        end - addr >= n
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
        let done = chunk.ends_with(b"\n");
        // A bad header invalidates the entire record across continuation chunks.
        let (v, used, start) = match pending.take() {
            Some((v, u)) => (v, u, 0),
            None => parse(chunk).map_or((None, 0, 0), |(v, p)| {
                (Some(v), 0, chunk.len().saturating_sub(p.len()))
            }),
        };
        let bytes = some_or_return!(chunk.get_mut(start..), false);
        let stop = v.as_ref().is_some_and(|v| visit(v, used, bytes));
        pending = (!done).then_some((v, used + bytes.len()));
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
    let t = path.strip_suffix(b"\n")?;
    let (len, mut src, mut dst) = (t.strip_suffix(b"\r").unwrap_or(t).len(), 0, 0);
    while src < len {
        let mut b = *path.get(src)?;
        src += 1;
        if b == b'\\' {
            if let Some(val) = path.get(src..src + 3).and_then(|s| number(s, 8)) {
                (b, src) = (val as u8, src + 3);
            }
        }
        *path.get_mut(dst)? = b;
        dst += 1;
    }
    *path.get_mut(dst)? = 0;
    let s = CStr::from_bytes_until_nul(path).ok()?;
    let b = s.to_bytes();
    (b.starts_with(b"/") && !b.ends_with(b" (deleted)")).then_some(s)
}

// Parse a `module:symbol` or decimal address target into a resolved runtime address.
pub fn parse_target(
    arg: &CStr,
    path: &mut [u8],
    resolve: impl FnOnce(&mut [u8], &CStr) -> Result<usize, i32>,
) -> Result<usize, i32> {
    let b = arg.to_bytes();
    let i = some_or_return!(b.iter().rposition(|&c| c == b':'), decimal(b).ok_or(-22));
    return_if!(i >= 4096 || i + 1 == b.len(), Err(-22));
    let module = b.get(..i).ok_or(-22)?;
    let symbol_bytes = arg.to_bytes_with_nul().get(i + 1..).ok_or(-22)?;
    let symbol = CStr::from_bytes_with_nul(symbol_bytes).map_err(|_| -22)?;
    join(path, &[module]).ok_or(-22)?;
    let addr = resolve(path, symbol)?;
    (addr != 0).then_some(addr).ok_or(-2)
}

// Parse `/proc/<pid|self>/map_files/<lo>-<hi>` into `(pid, lo, hi)`.
pub fn map_file(path: &[u8], self_pid: Option<u32>, hex_prefix: bool) -> Option<(u32, u64, u64)> {
    let (p, rest) = split(path.strip_prefix(b"/proc/")?, b'/')?;
    let pid = if p == b"self" {
        self_pid
    } else {
        number(p, 10)?.try_into().ok()
    }?;
    let (a, b) = split(rest.strip_prefix(b"map_files/")?, b'-')?;
    let hex = |s: &[u8]| {
        let t = s.strip_prefix(b"0x").or_else(|| s.strip_prefix(b"0X"));
        number(if hex_prefix { t.unwrap_or(s) } else { s }, 16)
    };
    Some((pid, hex(a)?, hex(b)?))
}

// Resolve a `/proc/<pid>/map_files/<lo>-<hi>` link target for this process.
pub fn link(path: &[u8]) -> Option<Link> {
    let pid = u32::try_from(crate::sys::os::getpid()).ok();
    let (pid, lo, hi) = map_file(path, pid, false)?;
    let pid = i32::try_from(pid).ok()?;
    (pid > 0 && lo < hi).then_some((pid, (lo, hi)))
}

// Keep filenames as bytes, including embedded spaces and non-UTF-8 names.
pub fn scan_range(w: (u64, u64), o: &mut [u8], f: impl FnMut(&mut [u8]) -> usize) -> Option<File> {
    let mut hit = None;
    let step = records(|v, u, b| {
        return_if!(u != 0 || (v.lo, v.hi) != w || !b.ends_with(b"\n"), false);
        hit = decode(b).and_then(|s| join(o, &[s.to_bytes()]).map(|_| v.id));
        hit.is_some()
    });
    lines::<8192>(f, step);
    hit
}

pub fn proc_stat(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let open = data.iter().position(|&byte| byte == b'(')?;
    let close = data.iter().rposition(|&byte| byte == b')')?;
    Some((data.get(open + 1..close)?, data.get(close + 1..)?))
}

#[cfg(target_os = "linux")]
mod proc_maps {
    use super::*;
    use crate::sys::abi::AT_FDCWD;
    use crate::sys::linux::{getpid, id, stat, syscalls, LongPath, OwnedFd, EXE};
    use crate::Path;

    pub const TRACEPOINT_BASE: i32 = 0x4000_0000;
    pub fn tracefs_hash(parts: &[&[u8]]) -> i32 {
        let step = |h: u32, &b: &u8| (h ^ u32::from(b)).wrapping_mul(16777619);
        let hash = parts.iter().flat_map(|p| p.iter()).fold(2166136261, step);
        1024 + (hash % 100_000_000) as i32
    }
    pub fn syscall_nr(name: &[u8]) -> Option<i32> {
        let key = if name == b"umount2" { b"umount" } else { name };
        syscalls().find_map(|(entry, nr)| (entry.as_bytes() == key).then_some(nr))
    }
    pub fn synthetic_tracepoint(event: &[u8]) -> Option<i32> {
        let (name, exit) = match event {
            b"raw_syscalls/sys_enter" => return Some(TRACEPOINT_BASE),
            b"raw_syscalls/sys_exit" => return Some(TRACEPOINT_BASE + 1),
            _ if let Some(rest) = event.strip_prefix(b"syscalls/sys_enter_") => (rest, 0),
            _ => (event.strip_prefix(b"syscalls/sys_exit_")?, 1),
        };
        let lim = (i32::MAX - TRACEPOINT_BASE) / 2 - 1;
        let nr = syscall_nr(name).filter(|&n| (0..lim).contains(&n))?;
        Some(TRACEPOINT_BASE + 2 * (nr + 1) + exit)
    }

    fn proc_path<'a>(pid: i32, tid: i32, name: &CStr, buf: &'a mut [u8; 64]) -> Option<&'a CStr> {
        let (mut pbuf, mut tbuf) = ([0u8; 24], [0u8; 24]);
        let pid_s = decimal_i64(pid as i64, &mut pbuf);
        let task = (tid > 0).then(|| [b"/task/".as_slice(), decimal_i64(tid as i64, &mut tbuf)]);
        let [dir, tid_s] = task.unwrap_or_default();
        join(buf, &[b"/proc/", pid_s, dir, tid_s, b"/", name.to_bytes()])?;
        CStr::from_bytes_until_nul(buf).ok()
    }
    pub fn proc_file(pid: i32, tid: i32, name: &CStr) -> Option<OwnedFd> {
        return_if!(pid == 0, OwnedFd::open(c"/proc", 0));
        OwnedFd::open(proc_path(pid, tid, name, &mut [0; 64])?, 0)
    }
    pub fn proc_read<'a>(pid: i32, tid: i32, name: &CStr, out: &'a mut [u8]) -> &'a [u8] {
        let len = proc_file(pid, tid, name).map_or(0, |fd| fd.read(out));
        out.get(..len).unwrap_or_default()
    }
    pub fn proc_ids<R>(pid: i32, mut visit: impl FnMut(i32) -> R) {
        some_or_return!(proc_file(pid, 0, c"task")).entries(|entry| {
            let id = some_or_return!(number(entry.to_bytes(), 10).filter(|&val| val > 0));
            let _ = visit(id as i32);
        });
    }
    pub fn same_uid(pid: i32, uid: u32) -> bool {
        let ok = |dir| stat(AT_FDCWD as i32, dir).is_some_and(|meta| meta[4] as u32 == uid);
        proc_path(pid, 0, c"", &mut [0; 64]).is_some_and(ok)
    }

    /// Keep the descriptor alive for exactly one scan, including early returns.
    pub fn reader() -> impl FnMut(&mut [u8]) -> usize {
        let fd = OwnedFd::open(c"/proc/self/maps", 0);
        move |buf| fd.as_ref().map_or(0, |f| f.read(buf))
    }
    fn target_id(name: &CStr) -> (&CStr, Option<File>) {
        let name = if name.is_empty() { EXE } else { name };
        (name, id(name))
    }
    fn matcher(name: &CStr) -> impl Fn(&CStr) -> bool + '_ {
        let (name, wanted) = target_id(name);
        move |p| {
            let base = p.to_bytes().rsplit(|&b| b == b'/').next();
            p == name || base == Some(name.to_bytes()) || wanted.is_some_and(|i| id(p) == Some(i))
        }
    }
    fn scan<T>(mut visit: impl FnMut(&Vma, &mut [u8]) -> Option<T>) -> Option<T> {
        let (mut res, mut lp) = (None, LongPath::default());
        let step = records(|v, used, b| {
            let done = b.ends_with(b"\n");
            let p = if done && used == 0 {
                b
            } else {
                let buf = some_or_return!(lp.get(), false);
                let end = some_or_return!(used.checked_add(b.len()), false);
                let dst = some_or_return!(buf.get_mut(used..end), false);
                return_if!(dst.len() != b.len(), false);
                dst.copy_from_slice(b);
                return_if!(!done, false);
                some_or_return!(buf.get_mut(..end), false)
            };
            res = visit(v, p);
            res.is_some()
        });
        lines::<512>(reader(), step);
        res
    }

    #[inline(never)]
    // Verify a mapping's device/inode identity against `/proc/self/maps`.
    pub fn resolve(lo: u64, hi: u64, out: &mut Path) -> bool {
        scan(|v, p| {
            return_if!(v.hi <= lo || v.lo >= hi, None);
            let ok = decode(p).and_then(|s| {
                join(out, &[s.to_bytes()])?;
                id(s).map(|[i, a, c]| v.id == [i, a, c] || v.id == [0, a, c])
            });
            Some(ok == Some(true))
        }) == Some(true)
    }

    // Return the total readable span covering `name`, or check whether `addr` falls inside it.
    pub fn ranges(name: &CStr, addr: Option<usize>) -> usize {
        let (matches, mut lo, mut hi) = (matcher(name), u64::MAX, 0);
        scan(|v, p| {
            let skip = v.perms[0] != b'r' || !p.starts_with(b"/");
            return_if!(skip || addr.is_some_and(|a| !v.has(a, 1)), None);
            // Range lookup historically consumes only the first pathname token.
            if let Some(end) = p.iter_mut().find(|b| b.is_ascii_whitespace()) {
                *end = 0;
            }
            return_if!(!CStr::from_bytes_until_nul(p).is_ok_and(&matches), None);
            (lo, hi) = (lo.min(v.lo), hi.max(v.hi));
            addr
        });
        hi.saturating_sub(lo) as usize
    }

    pub fn offset(name: &CStr, off: usize) -> Option<usize> {
        let (target, wanted) = target_id(name);
        if let Some(a) = scan(|v, p| {
            let d = (off as u64).checked_sub(v.offset)?;
            return_if!(v.perms[2] != b'x' || d >= v.hi - v.lo, None);
            let p = decode(p)?;
            let hit = p == target || wanted.is_some_and(|i| i == v.id || Some(i) == id(p));
            hit.then_some((v.lo + d) as usize)
        }) {
            return Some(a);
        }
        // Base-relative fallback must reject overflow and holes between VMAs.
        let base = image(target, None);
        let addr = base.checked_add(off)?;
        (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
    }

    // An empty module names the executable.
    pub fn image(name: &CStr, sym: Option<&CStr>) -> usize {
        let matches = matcher(name);
        scan(|v, b| {
            return_if!(v.offset != 0 || v.perms[0] != b'r', None);
            let p = decode(b).filter(|p| matches(p))?;
            let base = v.lo as usize;
            let pc = sym.map_or(Some(base), |k| crate::elf::symbol(p, base, k))?;
            (pc != 0).then_some(pc)
        })
        .unwrap_or(0)
    }

    fn resolve_mod<'a>(raw: &'a CStr, ok: bool, lp: &'a mut LongPath) -> Result<&'a CStr, i32> {
        let pid = getpid() as u32;
        let mf = map_file(raw.to_bytes(), ok.then_some(pid), true);
        let (mpid, lo, hi) = some_or_return!(mf, Ok(raw));
        let buf = lp.get().ok_or(-12)?;
        return_if!(mpid != pid || lo >= hi || !resolve(lo, hi, buf), Err(-2));
        CStr::from_bytes_until_nul(buf).map_err(|_| -2)
    }
    pub fn uprobe_mapped(name: &CStr, allow_self: bool) -> bool {
        return_if!(name.is_empty(), true);
        resolve_mod(name, allow_self, &mut LongPath::default()).is_ok_and(|p| image(p, None) != 0)
    }
    pub fn uprobe_parse(arg: &CStr, allow_sym: bool) -> Result<usize, i32> {
        let (mut small, mut tmp, mut lp) = ([0; 256], LongPath::default(), LongPath::default());
        let buf = if arg.count_bytes() < 256 {
            &mut small[..]
        } else {
            tmp.get().ok_or(-12)?
        };
        parse_target(arg, buf, |path, key| {
            let raw = CStr::from_bytes_until_nul(path).map_err(|_| -22)?;
            let m = resolve_mod(raw, allow_sym, &mut lp)?;
            let k = key.to_bytes();
            if k.first().is_some_and(u8::is_ascii_digit) {
                return offset(m, decimal(k).ok_or(-22)?).ok_or(-2);
            }
            allow_sym.then(|| image(m, Some(key))).ok_or(-22)
        })
    }

    #[test]
    fn text_vma() {
        let (pc, mut found) = (text_vma as *const () as u64, false);
        scan(|v, _| {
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
    for i in [4, 1545, 1609] {
        input[i] = b'\n';
    }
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
