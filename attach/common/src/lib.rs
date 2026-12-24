// SPDX-License-Identifier: MIT
#![no_std]
// Short-circuit validation without evaluating the error path on success.
#[doc(hidden)]
#[macro_export]
macro_rules! return_if {
    ($condition:expr) => {
        $crate::return_if!($condition, ())
    };
    ($condition:expr, $value:expr $(,)?) => {
        if $condition {
            return $value;
        }
    };
}

// A failed lookup at the ABI edge must return the caller's sentinel.
#[doc(hidden)]
#[macro_export]
macro_rules! some_or_return {
    ($value:expr, $miss:expr $(,)?) => {
        match $value {
            Some(v) => v,
            None => return $miss,
        }
    };
}

mod tls;
pub use tls::process_attach_callbacks_suppressed;
#[cfg(target_os = "linux")]
#[macro_use]
pub mod sys;
pub mod elf;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod maps;
pub mod target;
#[cfg(all(target_os = "linux", feature = "uprobe"))]
pub mod uprobe;
pub type Addr = *mut core::ffi::c_void;
pub type Str = *const core::ffi::c_char;
pub type Path = [u8; 4096];
#[cfg(target_os = "linux")]
type Id = [u64; 3];

pub type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;

/// # Safety
/// The registration callback must accept the supplied context and helper addresses.
#[allow(unsafe_code)]
pub unsafe fn register_helpers(
    reg: unsafe extern "C" fn(Addr, u32, Str, Addr) -> i32,
    ctx: Addr,
    [arg, ret, value]: [Helper; 3],
) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", arg),
        (184, c"bpf_get_func_ret_id", ret),
        (186, c"bpf_get_retval", value),
    ] {
        let rc = unsafe { reg(ctx, id, name.as_ptr(), f as Addr) };
        return_if!(rc != 0, rc);
    }
    0
}

// The loader and VM must agree on which programs bypass host compilation.
pub fn device_program(name: &[u8], cuda: bool, rocm: bool) -> (bool, bool) {
    (
        cuda && name.starts_with(b"cuda__"),
        rocm && name.ends_with(b"__rocm"),
    )
}

mod headers;
pub use headers::{headers, lines, number};

#[cfg(target_os = "linux")]
pub fn read_maps<const N: usize>(visit: impl FnMut(&mut [u8]) -> bool) {
    if let Some(fd) = linux::OwnedFd::open(c"/proc/self/maps", 0) {
        lines::<N>(|buf| fd.read(buf), visit);
    }
}

#[cfg(target_os = "linux")]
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

#[cfg(target_os = "linux")]
mod proc_maps {
    use super::linux::{id, EXE};
    use super::maps::{decode, parse, Vma};
    use super::{read_maps, LongPath, Path};
    use core::ffi::CStr;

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
                    let (v, path) = some_or_return!(parse(chunk), false);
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
            return_if!(
                complete,
                buf.get_mut(..end).is_some_and(|path| visit(&v, path))
            );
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
        let matches = matcher(name);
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
            if CStr::from_bytes_until_nul(path).is_ok_and(&matches) {
                start = start.min(v.lo);
                end = end.max(v.hi);
                return addr.is_some();
            }
            false
        });
        end.saturating_sub(start) as usize
    }

    pub fn offset(name: &CStr, off: usize) -> Option<usize> {
        let target = if name.is_empty() { EXE } else { name };
        let wanted = id(target);
        let mut result = None;
        scan(None, |v, path| {
            let delta = some_or_return!((off as u64).checked_sub(v.offset), false);
            return_if!(
                v.perms[2] != b'x' || delta >= v.hi.saturating_sub(v.lo),
                false
            );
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
            let base = image(target, None);
            let addr = base.checked_add(off)?;
            (base != 0 && ranges(target, Some(addr)) != 0).then_some(addr)
        })
    }

    // An empty module names the executable.
    pub fn image(name: &CStr, symbol: Option<&CStr>) -> usize {
        let matches = matcher(name);
        let mut pc = 0;
        scan(None, |v, bytes| {
            return_if!(v.offset != 0 || v.perms[0] != b'r', false);
            let path = some_or_return!(decode(bytes), false);
            return_if!(!matches(path), false);
            let base = v.lo as usize;
            pc = symbol.map_or(base, |key| {
                super::linux::symbol(path, base, key).unwrap_or(0)
            });
            pc != 0
        });
        pc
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
