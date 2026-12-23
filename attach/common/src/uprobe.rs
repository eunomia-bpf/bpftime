// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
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
    let pid = if cfg!(feature = "inline-hook") && pid == "self" {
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
    return_if!(name.is_null() || buf.is_null(), ptr::null());
    // The caller may pass the same storage for input and output.
    let (pid, lo, hi) = some_or_return!(map_file(unsafe { cstr(name) }), name);
    if pid == unsafe { getpid() } as u32 && lo < hi && maps::resolve(lo, hi, unsafe { &mut *buf }) {
        buf.cast()
    } else {
        ptr::null()
    }
}
unsafe fn cstr<'a>(name: Str) -> &'a CStr {
    unsafe { name.as_ref() }.map_or(c"", |_| unsafe { CStr::from_ptr(name) })
}

/// # Safety
/// Non-null names must be valid C strings.
#[no_mangle]
pub unsafe extern "C" fn bpftime_local_symbol(name: Str) -> Addr {
    unsafe { name.as_ref() }.map_or(ptr::null_mut(), |_| {
        lookup(unsafe { cstr(name) }, true) as Addr
    })
}

#[no_mangle]
unsafe extern "C" fn get_module_base_addr(name: Str) -> Addr {
    lookup(unsafe { cstr(name) }, false) as Addr
}

#[no_mangle]
unsafe extern "C" fn resolve_function_addr_by_module_offset(name: Str, offset: usize) -> Addr {
    maps::offset(unsafe { cstr(name) }, offset, lookup).unwrap_or(0) as Addr
}

#[no_mangle]
unsafe extern "C" fn module_mapped_extent(name: Str) -> usize {
    maps::ranges(unsafe { cstr(name) }, None)
}

#[no_mangle]
unsafe extern "C" fn module_contains_address(name: Str, addr: usize) -> bool {
    maps::ranges(unsafe { cstr(name) }, Some(addr)) != 0
}

unsafe fn is_module_mapped(p: Str) -> bool {
    let name = unsafe { cstr(p) };
    match map_file(name) {
        Some((pid, lo, hi)) => pid == unsafe { getpid() } as u32 && lo < hi && mapped_range(lo, hi),
        None => lookup(name, false) != 0,
    }
}

// Only map_files needs scratch space. Finish the scan before lookup reopens maps.
#[inline(never)]
fn mapped_range(lo: u64, hi: u64) -> bool {
    LongPath::default().get().is_some_and(|path| {
        maps::resolve(lo, hi, path)
            && CStr::from_bytes_until_nul(path).is_ok_and(|p| lookup(p, false) != 0)
    })
}

/// # Safety
/// A non-null name must be a valid C string.
pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
    name.is_null() || unsafe { *name } == 0 || unsafe { is_module_mapped(name) }
}
/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let bytes = unsafe { cstr(arg) }.to_bytes();
    let mut small = [0; 256];
    // A map_files name can expand to a full pathname.
    if bytes.len() < small.len() && !bytes.starts_with(b"/proc/") {
        return unsafe { bpftime_uprobe_target(arg, small.as_mut_ptr(), out) };
    }
    let mut large = LongPath::default();
    let Some(path) = large.get() else {
        unsafe { *out = ptr::null_mut() };
        return -12;
    };
    unsafe { bpftime_uprobe_target(arg, path.as_mut_ptr(), out) }
}
/// # Safety
/// Supply disjoint input, address slot and space for the terminated module
/// name (4096 bytes for map_files, which may expand during resolution).
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_target(arg: Str, path: *mut u8, out: *mut Addr) -> i32 {
    unsafe {
        target::parse(arg, path, out, |path, key| {
            let module = bpftime_uprobe_path(path.cast(), path.cast());
            return_if!(module.is_null(), Err(-2));
            if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
                let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
                Ok(resolve_function_addr_by_module_offset(module, offset))
            } else {
                #[cfg(feature = "inline-hook")]
                return Ok(find(Some(CStr::from_ptr(module)), Some(key)) as Addr);
                #[cfg(not(feature = "inline-hook"))]
                Err(-22)
            }
        })
    }
}

#[cfg(not(feature = "inline-hook"))]
mod loader {
    use super::*;
    #[cfg(test)]
    use linux::{id, symbol};
    core::arch::global_asm!(".hidden find_module_export_by_name, bpftime_uprobe_path");

    extern "C" {
        fn dlopen(path: Str, flags: i32) -> Addr;
        fn dlsym(handle: Addr, symbol: Str) -> Addr;
        fn dlclose(handle: Addr) -> i32;
    }

    // Copy names and load addresses only. Open the files outside the loader lock.
    struct Batch<'a> {
        skip: usize,
        exe: usize,
        path: &'a mut [u8],
        bases: &'a mut [usize],
        count: usize,
        symbols: bool,
    }

    unsafe extern "C" fn capture(m: &elf::Module, _: usize, data: Addr) -> i32 {
        let b = unsafe { &mut *data.cast::<Batch>() };
        if b.skip > 0 {
            b.skip -= 1;
            return 0;
        }
        let slot = some_or_return!(b.bases.get_mut(b.count), 1);
        let name = unsafe { cstr(m.name) }.to_bytes_with_nul();
        let exe = b.count == 0 && name.len() == 1 && b.exe > 0;
        let len = if exe { b.exe } else { name.len() };
        let Some(dst) = b.path.split_off_mut(..len) else {
            if b.count == 0 {
                b.count = usize::MAX;
            }
            return 1;
        };
        if dst.len() == name.len() {
            dst.copy_from_slice(name);
        }
        let mut base = usize::MAX;
        if !b.symbols {
            for i in 0..m.count {
                let p = elf::program(unsafe { &*m.headers.add(i as usize) });
                if p.kind == 1 {
                    // PT_LOAD
                    base = base.min(m.bias.wrapping_add(p.vaddr).wrapping_sub(p.offset));
                }
            }
        }
        *slot = if base == usize::MAX { m.bias } else { base };
        b.count += 1;
        0
    }

    pub(super) fn batch(skip: usize, path: &mut [u8], bases: &mut [usize], symbols: bool) -> usize {
        let mut exe = 0;
        if skip == 0 {
            let src = c"/proc/self/exe".as_ptr();
            let dst = path.as_mut_ptr();
            let n =
                unsafe { linux!(267, 78, -100isize, src, dst, path.len(), 0, 0) }.max(0) as usize;
            let end = some_or_return!(path.get_mut(n), usize::MAX);
            *end = 0;
            exe = n + 1;
        }
        let mut batch = Batch {
            exe,
            skip,
            path,
            bases,
            count: 0,
            symbols,
        };
        unsafe { elf::dl_iterate_phdr(capture, (&raw mut batch).cast()) };
        batch.count
    }

    #[no_mangle]
    unsafe extern "C" fn find_module_export_by_name(module: Str, symbol: Str) -> Addr {
        return_if!(symbol.is_null(), ptr::null_mut());
        return_if!(unsafe { cstr(module) }.is_empty(), unsafe {
            dlsym(ptr::null_mut(), symbol)
        });
        let handle = unsafe { dlopen(module, 1 | 4) }; // RTLD_LAZY | RTLD_NOLOAD
        return_if!(handle.is_null(), ptr::null_mut());
        let p = unsafe { dlsym(handle, symbol) };
        unsafe { dlclose(handle) };
        p
    }

    #[test]
    fn lookup_failures_preserve_errno() {
        extern "C" {
            fn __errno_location() -> *mut i32;
        }
        let missing = c"/proc/self/exe/missing";
        unsafe {
            *__errno_location() = 123;
            assert_eq!(id(missing), None);
            assert_eq!(symbol(missing, 0, c"missing"), None);
            assert!(find_module_export_by_name(missing.as_ptr(), c"missing".as_ptr()).is_null());
            assert_eq!(*__errno_location(), 123);
        }
    }
}
#[cfg(not(feature = "inline-hook"))]
fn lookup(name: &CStr, symbol: bool) -> usize {
    let mut small = [0; 512];
    let mut path = &mut small[..];
    let mut large = LongPath::default();
    let mut addrs = [0; 16];
    let mut skip = 0;
    loop {
        let n = loader::batch(skip, path, &mut addrs, symbol);
        if n == usize::MAX && path.len() < 4096 {
            let Some(buf) = large.get() else { return 0 };
            path = buf;
            continue;
        }
        let Some(bases @ [_, ..]) = addrs.get(..n) else {
            return 0;
        };
        skip += n;
        let names = path.split_inclusive(|&b| b == 0);
        for (&base, bytes) in bases.iter().zip(names) {
            let p = CStr::from_bytes_with_nul(bytes).unwrap_or(c"");
            if symbol {
                if let Some(addr) = linux::symbol(p, base, name) {
                    return addr;
                }
            } else if name.is_empty() || maps::matches(p, name) {
                return base;
            }
        }
    }
}

// An unqualified symbol searches every image. An empty module names the executable.
#[cfg(feature = "inline-hook")]
fn find(module: Option<&CStr>, sym: Option<&CStr>) -> usize {
    let module = module.map_or(c"", |m| if m.is_empty() { c"/proc/self/exe" } else { m });
    let mut pc = 0;
    maps::image(module, |path, base| {
        pc = sym.map_or(base, |name| linux::symbol(path, base, name).unwrap_or(0));
        pc != 0
    });
    pc
}

#[cfg(feature = "inline-hook")]
fn lookup(name: &CStr, sym: bool) -> usize {
    find((!sym).then_some(name), sym.then_some(name))
}
