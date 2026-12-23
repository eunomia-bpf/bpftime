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

/// # Safety
/// A non-null name must be a valid C string.
pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
    name.is_null() || *name == 0 || is_module_mapped(name)
}
/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    if arg.is_null() || out.is_null() {
        return -22;
    }
    let bytes = cstr(arg).to_bytes();
    let mut small = [0; 256];
    // A map_files name can expand to a full pathname.
    if bytes.len() < small.len() && !bytes.starts_with(b"/proc/") {
        return bpftime_uprobe_target(arg, small.as_mut_ptr(), out);
    }
    let mut large = bpftime_attach_common::LongPath::default();
    let Some(path) = large.get() else {
        *out = core::ptr::null_mut();
        return -12;
    };
    bpftime_uprobe_target(arg, path.as_mut_ptr(), out)
}
/// # Safety
/// Supply disjoint input, address slot and space for the terminated module
/// name (4096 bytes for map_files, which may expand during resolution).
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_target(arg: Str, path: *mut u8, out: *mut Addr) -> i32 {
    bpftime_attach_common::target::parse(arg, path, out, |path, key| {
        let module = bpftime_uprobe_path(path.cast(), path.cast());
        if module.is_null() {
            return Err(-2);
        }
        if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
            let offset = bpftime_attach_common::target::decimal(key.to_bytes()).ok_or(-22)?;
            Ok(resolve_function_addr_by_module_offset(module, offset))
        } else {
            symbolic(CStr::from_ptr(module), key)
                .map(|pc| pc as Addr)
                .ok_or(-22)
        }
    })
}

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
    bpftime_attach_common::LongPath::default()
        .get()
        .is_some_and(|path| {
            maps::resolve(lo, hi, path)
                && CStr::from_bytes_until_nul(path).is_ok_and(|p| lookup(p, false) != 0)
        })
}
