// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
pub mod btf;
pub mod elf;
pub mod linux;
#[path = "maps.rs"]
mod vma;
// Inline hooks supply their own resolver with the same C symbols.
#[cfg(feature = "uprobe")]
pub mod uprobe;
pub type Addr = *mut core::ffi::c_void;
pub type Str = *const core::ffi::c_char;
pub type Path = [u8; 4096];
type Id = [u64; 3];

// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[inline(never)]
pub fn lines<const N: usize>(
    mut fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(&mut [u8]) -> bool,
) {
    let mut buf = [0; N];
    let mut used = 0;
    while let Some(rest) = buf.get_mut(used..) {
        let n = fill(rest);
        if n == 0 || n > rest.len() {
            break;
        }
        let end = used + n;
        let mut start = 0;
        for i in used..end {
            if buf.get(i) == Some(&b'\n') || (start == 0 && i + 1 == N) {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    return;
                }
                start = i + 1;
            }
        }
        used = end - start;
        if start < end && end <= N && start != 0 {
            buf.copy_within(start..end, 0);
        }
    }
}

pub fn read_maps<const N: usize>(visit: impl FnMut(&mut [u8]) -> bool) {
    linux::with_file(c"/proc/self/maps", 0, |fd| {
        lines::<N>(|buf| linux::read(fd, buf), visit);
    });
}

pub use linux::LongPath;

#[test]
fn maps_window_handles_short_reads_and_long_paths() {
    let mut input = [b'x'; 1610];
    for i in [4, 1545, 1609] {
        input[i] = b'\n';
    }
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

pub mod maps {
    #![forbid(unsafe_code)]
    use super::vma::decode;
    pub use super::vma::{parse, Vma};
    use super::{linux::id, read_maps, LongPath, Path};
    use core::ffi::CStr;

    const EXE: &CStr = c"/proc/self/exe";

    pub fn matches(path: &CStr, name: &CStr) -> bool {
        path == name
            || path.to_bytes().rsplit(|&b| b == b'/').next() == Some(name.to_bytes())
            || id(name).is_some_and(|wanted| id(path) == Some(wanted))
    }

    // A full window can end in the pathname. Keep the parsed header and
    // stream the remaining chunks into the caller's buffer. Range and offset
    // queries only need extra space for a line larger than the window.
    fn scan(
        mut out: Option<(u64, u64, &mut Path)>,
        mut visit: impl FnMut(&Vma, &mut [u8]) -> bool,
    ) {
        let mut large = LongPath::default();
        let mut pending = None;
        read_maps::<512>(|chunk| {
            let complete = chunk.last() == Some(&b'\n');
            let (v, bytes, used) = match pending.take() {
                Some((v, n)) => (v, chunk, n),
                None => {
                    let Some((v, path)) = parse(chunk) else {
                        return false;
                    };
                    let start = chunk.len() - path.len();
                    (v, &mut chunk[start..], 0)
                }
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
}
