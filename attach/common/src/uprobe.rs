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

/// Ordinary paths borrow the input. A resolved `map_files` path borrows the buffer.
pub fn path<'a>(name: &'a CStr, buf: &'a mut Path) -> Option<&'a CStr> {
    match map_file(name) {
        Some(range) => resolve(range, buf),
        None => Some(name),
    }
}

pub fn local_symbol(name: &CStr) -> Option<usize> {
    let addr = lookup(name, true);
    (addr != 0).then_some(addr)
}

pub fn module_base(name: &CStr) -> usize {
    lookup(name, false)
}

pub fn module_offset(name: &CStr, offset: usize) -> Option<usize> {
    maps::offset(name, offset, lookup)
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
            return Ok(find(Some(module), Some(key)));
            #[cfg(not(feature = "inline-hook"))]
            Err(-22)
        }
    })
}

#[cfg(not(feature = "inline-hook"))]
pub use loader::module_export;

#[cfg(not(feature = "inline-hook"))]
#[allow(unsafe_code)]
mod loader {
    use super::*;
    #[cfg(test)]
    use linux::{id, symbol};

    extern "C" {
        fn dlopen(path: Str, flags: i32) -> Addr;
        fn dlsym(handle: Addr, symbol: Str) -> Addr;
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
        let name = if m.name.is_null() {
            c""
        } else {
            unsafe { CStr::from_ptr(m.name) }
        };
        let name = name.to_bytes_with_nul();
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

    /// An empty module searches the global scope. Only query already loaded images.
    pub fn module_export(module: &CStr, symbol: &CStr) -> Option<usize> {
        let addr = unsafe {
            if module.is_empty() {
                dlsym(core::ptr::null_mut(), symbol.as_ptr())
            } else {
                // RTLD_LAZY | RTLD_NOLOAD
                let handle = linux::DlHandle::from_raw(dlopen(module.as_ptr(), 1 | 4))?;
                dlsym(handle.as_raw(), symbol.as_ptr())
            }
        };
        (!addr.is_null()).then_some(addr as usize)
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
            assert_eq!(module_export(missing, c"missing"), None);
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

#[cfg(feature = "inline-hook")]
pub fn module_export(module: &CStr, symbol: &CStr) -> Option<usize> {
    let addr = find((!module.is_empty()).then_some(module), Some(symbol));
    (addr != 0).then_some(addr)
}
