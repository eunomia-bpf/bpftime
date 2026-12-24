// SPDX-License-Identifier: MIT
use super::*;
use core::ffi::CStr;

#[allow(unsafe_code)]
unsafe extern "C" {
    safe fn getpid() -> i32;
}
fn map_file(name: &CStr) -> Option<(u32, u64, u64)> {
    let path = core::str::from_utf8(name.to_bytes().strip_prefix(b"/proc/")?).ok()?;
    let (pid, rest) = path.split_once('/')?;
    let range = rest.strip_prefix("map_files/")?;
    let (lo, hi) = range.split_once('-')?;
    let hex = |s: &str| {
        let digits = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"));
        u64::from_str_radix(digits.unwrap_or(s), 16).ok()
    };
    let pid = if cfg!(feature = "inline-hook") && pid == "self" {
        getpid() as u32
    } else {
        pid.parse().ok()?
    };
    Some((pid, hex(lo)?, hex(hi)?))
}

#[test]
fn complete_map_file_names_only() {
    assert_eq!(map_file(c"/proc/0/map_files/ab-FF"), Some((0, 171, 255)));
    assert_eq!(map_file(c"/proc/0/map_files/ab-cd (deleted)"), None);
    assert_eq!(map_file(c"/proc/0/map_files/ab-"), None);
    assert_eq!(map_file(c"/proc/0/map_files/ab-10000000000000000"), None);
}

pub use maps::offset as module_offset;

pub fn module_base(name: &CStr) -> usize {
    maps::image(name, None)
}

pub fn module_mapped_extent(name: &CStr) -> usize {
    maps::ranges(name, None)
}

pub fn module_contains_address(name: &CStr, addr: usize) -> bool {
    maps::ranges(name, Some(addr)) != 0
}

fn resolve((pid, lo, hi): (u32, u64, u64), path: &mut Path) -> Option<&CStr> {
    (pid == getpid() as u32 && lo < hi && maps::resolve(lo, hi, path)).then_some(())?;
    CStr::from_bytes_until_nul(path).ok()
}

fn is_module_mapped(name: &CStr) -> bool {
    return_if!(name.is_empty(), true);
    match map_file(name) {
        Some((pid, lo, hi)) => pid == getpid() as u32 && lo < hi && mapped_range(lo, hi),
        None => module_base(name) != 0,
    }
}

// Only map_files needs scratch space. Finish the scan before lookup reopens maps.
#[inline(never)]
fn mapped_range(lo: u64, hi: u64) -> bool {
    LongPath::default().get().is_some_and(|path| {
        maps::resolve(lo, hi, path)
            && CStr::from_bytes_until_nul(path).is_ok_and(|p| module_base(p) != 0)
    })
}

/// # Safety
/// A non-null name must be a valid C string.
#[allow(unsafe_code)]
pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
    name.is_null() || is_module_mapped(unsafe { CStr::from_ptr(name) })
}
/// # Safety
/// Supply a valid C string and writable address slot.
#[allow(unsafe_code)]
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let arg = unsafe { CStr::from_ptr(arg) };
    let mut small = [0; 256];
    let mut large = LongPath::default();
    // A map_files name can expand to a full pathname.
    let result = if arg.count_bytes() < small.len() && !arg.to_bytes().starts_with(b"/proc/") {
        target(arg, &mut small)
    } else {
        large.get().ok_or(-12).and_then(|path| target(arg, path))
    };
    unsafe { *out = result.unwrap_or(0) as Addr };
    result.err().unwrap_or(0)
}

pub fn target(arg: &CStr, path: &mut [u8]) -> Result<usize, i32> {
    target::parse(arg, path, |path, key| {
        let mut module = CStr::from_bytes_until_nul(path).map_err(|_| -22)?;
        if let Some(range) = map_file(module) {
            module = resolve(range, path.try_into().map_err(|_| -22)?).ok_or(-2)?;
        }
        if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
            let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
            module_offset(module, offset).ok_or(-2)
        } else {
            #[cfg(feature = "inline-hook")]
            return Ok(maps::image(module, Some(key)));
            #[cfg(not(feature = "inline-hook"))]
            Err(-22)
        }
    })
}

#[test]
#[allow(unsafe_code)]
fn lookup_failures_preserve_errno() {
    extern "C" {
        fn __errno_location() -> *mut i32;
    }
    let missing = c"/proc/self/exe/missing";
    unsafe {
        *__errno_location() = 123;
        assert_eq!(linux::id(missing), None);
        assert_eq!(linux::symbol(missing, 0, c"missing"), None);
        assert_eq!(*__errno_location(), 123);
    }
}
