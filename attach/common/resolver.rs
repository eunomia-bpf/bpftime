// SPDX-License-Identifier: MIT
use bpftime_attach_common::{maps, Path};
use core::ffi::CStr;
use core::ptr;
extern "C" {
    fn getpid() -> i32;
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
    let pid = if ALLOW_SELF && pid == "self" {
        (unsafe { getpid() }) as u32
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

/// # Safety
/// Supply a terminated name and a writable path buffer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_path(name: Str, buf: *mut Path) -> Str {
    if name.is_null() || buf.is_null() {
        return ptr::null();
    }
    // The caller may pass the same storage for input and output.
    let Some((pid, lo, hi)) = map_file(cstr(name)) else {
        return name;
    };
    if pid == getpid() as u32 && lo < hi && maps::resolve(lo, hi, &mut *buf) {
        buf.cast()
    } else {
        ptr::null()
    }
}
unsafe fn cstr<'a>(name: Str) -> &'a CStr {
    name.as_ref().map_or(c"", |_| CStr::from_ptr(name))
}

/// # Safety
/// Non-null names must be valid C strings.
#[no_mangle]
pub unsafe extern "C" fn bpftime_local_symbol(name: Str) -> Addr {
    name.as_ref()
        .map_or(ptr::null_mut(), |_| lookup(cstr(name), true) as Addr)
}

#[no_mangle]
unsafe extern "C" fn get_module_base_addr(name: Str) -> Addr {
    lookup(cstr(name), false) as Addr
}

#[no_mangle]
unsafe extern "C" fn resolve_function_addr_by_module_offset(name: Str, offset: usize) -> Addr {
    maps::offset(cstr(name), offset, lookup).unwrap_or(0) as Addr
}

#[no_mangle]
unsafe extern "C" fn module_mapped_extent(name: Str) -> usize {
    maps::ranges(cstr(name), None)
}

#[no_mangle]
unsafe extern "C" fn module_contains_address(name: Str, addr: usize) -> bool {
    maps::ranges(cstr(name), Some(addr)) != 0
}

include!("uprobe.rs");
unsafe fn is_module_mapped(p: Str) -> bool {
    let name = cstr(p);
    match map_file(name) {
        Some((pid, lo, hi)) => pid == getpid() as u32 && lo < hi && mapped_range(lo, hi),
        None => lookup(name, false) != 0,
    }
}

// Only map_files needs scratch space. Finish the scan before lookup reopens maps.
#[inline(never)]
fn mapped_range(lo: u64, hi: u64) -> bool {
    bpftime_attach_common::LongPath::default().get().is_some_and(|path| {
        maps::resolve(lo, hi, path)
            && CStr::from_bytes_until_nul(path).is_ok_and(|p| lookup(p, false) != 0)
    })
}
