// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
include!("../../common/panic.rs");
use bpftime_attach_common::{linux, LongPath};
use bpftime_attach_common::{Addr, Str};
const ALLOW_SELF: bool = false;
include!("../../common/resolver.rs");
mod loader {
    use super::*;
    use core::ptr;
    #[cfg(test)]
    use linux::{id, symbol};
    core::arch::global_asm!(".hidden find_module_export_by_name, bpftime_uprobe_path");

    #[repr(C)]
    struct Module {
        bias: usize,
        name: Str,
        headers: *const [usize; 7], // Elf64_Phdr
        count: u16,
    }
    type Visit = unsafe extern "C" fn(&Module, usize, Addr) -> i32;
    extern "C" {
        fn dl_iterate_phdr(visit: Visit, data: Addr) -> i32;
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

    unsafe extern "C" fn capture(m: &Module, _: usize, data: Addr) -> i32 {
        let b = &mut *data.cast::<Batch>();
        if b.skip > 0 {
            b.skip -= 1;
            return 0;
        }
        let Some(slot) = b.bases.get_mut(b.count) else {
            return 1;
        };
        let name = cstr(m.name).to_bytes_with_nul();
        let exe = b.count == 0 && name.len() == 1 && b.exe > 0;
        let len = if exe { b.exe } else { name.len() };
        let Some((dst, rest)) = core::mem::take(&mut b.path).split_at_mut_checked(len) else {
            if b.count == 0 {
                b.count = usize::MAX;
            }
            return 1;
        };
        if dst.len() == name.len() {
            dst.copy_from_slice(name);
        }
        b.path = rest;
        let mut base = usize::MAX;
        if !b.symbols {
            for i in 0..m.count {
                let p = &*m.headers.add(i as usize);
                if p[0] as u32 == 1 {
                    // PT_LOAD
                    base = base.min(m.bias.wrapping_add(p[2]).wrapping_sub(p[1]));
                }
            }
        }
        *slot = if base == usize::MAX { m.bias } else { base };
        b.count += 1;
        0
    }

    pub(crate) fn modules(
        skip: usize,
        path: &mut [u8],
        bases: &mut [usize],
        symbols: bool,
    ) -> usize {
        let mut exe = 0;
        if skip == 0 {
            let src = c"/proc/self/exe".as_ptr();
            let n = unsafe {
                bpftime_attach_common::linux!(
                    267,
                    78,
                    -100isize,
                    src,
                    path.as_mut_ptr(),
                    path.len(),
                    0,
                    0
                )
            };
            let Some(end) = path.get_mut(n.max(0) as usize) else {
                return usize::MAX;
            };
            *end = 0;
            exe = n.max(0) as usize + 1;
        }
        let mut batch = Batch {
            exe,
            skip,
            path,
            bases,
            count: 0,
            symbols,
        };
        unsafe { dl_iterate_phdr(capture, (&raw mut batch).cast()) };
        batch.count
    }

    #[no_mangle]
    unsafe extern "C" fn find_module_export_by_name(module: Str, symbol: Str) -> Addr {
        if symbol.is_null() {
            return ptr::null_mut();
        }
        if cstr(module).is_empty() {
            return dlsym(ptr::null_mut(), symbol);
        }
        let handle = dlopen(module, 1 | 4); // RTLD_LAZY | RTLD_NOLOAD
        if handle.is_null() {
            return ptr::null_mut();
        }
        let p = dlsym(handle, symbol);
        dlclose(handle);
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
fn lookup(name: &CStr, symbol: bool) -> usize {
    let mut small = [0; 512];
    let mut path = &mut small[..];
    let mut large = LongPath::default();
    let mut addrs = [0; 16];
    let mut skip = 0;
    loop {
        let n = loader::modules(skip, path, &mut addrs, symbol);
        if n == usize::MAX && path.len() < 4096 {
            let Some(buf) = large.get() else { return 0 };
            path = buf;
            continue;
        }
        if n == 0 || n > addrs.len() {
            return 0;
        }
        skip += n;
        let names = path.split_inclusive(|&b| b == 0);
        for (&base, bytes) in addrs.iter().take(n).zip(names) {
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

fn symbolic(_: &CStr, _: &CStr) -> Option<usize> {
    None
}
