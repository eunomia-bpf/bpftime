// SPDX-License-Identifier: MIT
// Return kernel errors directly without touching the host thread's errno.
#[inline(always)]
unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
    let rc: isize;
    #[cfg(target_arch = "x86_64")]
    core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") a,
        in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
        lateout("rcx") _, lateout("r11") _);
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") a => rc,
        in("x1") b, in("x2") c, in("x3") d, in("x4") e, in("x5") f);
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!("ecall", in("a7") nr, inlateout("a0") a => rc,
        in("a1") b, in("a2") c, in("a3") d, in("a4") e, in("a5") f);
    rc
}

// Linux syscall numbers on x86-64 and asm-generic (arm64, riscv64).
macro_rules! linux {
    ($x:literal, $a:literal, $($arg:expr),+) => {
        crate::linux::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
    };
}

use super::{elf, Addr, Id, Str};
use core::ffi::CStr;

pub(super) unsafe fn open(path: Str, flags: i32) -> i32 {
    linux!(257, 56, -100isize, path, flags, 0, 0, 0) as i32
}
pub(super) unsafe fn read(fd: i32, buf: Addr, n: usize) -> isize {
    linux!(0, 63, fd, buf, n, 0, 0, 0)
}
pub(super) unsafe fn close(fd: i32) {
    linux!(3, 57, fd, 0, 0, 0, 0, 0);
}
pub(super) unsafe fn map(len: usize, prot: usize, flags: usize, fd: isize) -> *mut u8 {
    linux!(9, 222, 0, len, prot, flags, fd, 0).max(0) as *mut u8
}
pub(super) unsafe fn munmap(p: *mut u8, len: usize) {
    linux!(11, 215, p, len, 0, 0, 0, 0);
}
// LP64 newfstatat: dev, ino and size are at byte offsets 0, 8 and 48.
fn stat(fd: i32, path: &CStr) -> Option<[u64; 18]> {
    let mut st = [0u64; 18];
    let flags = if fd >= 0 { 0x1000 } else { 0 }; // AT_EMPTY_PATH
    let rc = unsafe { linux!(262, 79, fd, path.as_ptr(), st.as_mut_ptr(), flags, 0, 0) };
    (rc == 0).then_some(st)
}
pub(super) fn id(path: &CStr) -> Option<Id> {
    let st = stat(-100, path)?;
    let d = st[0];
    let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
    let minor = (d & 0xff) | (d >> 12 & 0xffffff00);
    Some([st[1], major, minor])
}

pub(super) fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    unsafe {
        let fd = open(path.as_ptr(), 0x80000);
        if fd < 0 {
            return None;
        }
        let n = stat(fd, c"").map_or(0, |st| st[6] as isize);
        let mapping = (n >= 64).then(|| map(n as usize, 1, 2, fd as isize));
        close(fd);
        let p = mapping.filter(|p| !p.is_null())?;
        let bytes = core::slice::from_raw_parts(p, n as usize);
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        let pc = elf::symbol(bytes, name.to_bytes_with_nul()).and_then(|v| bias.checked_add(v));
        munmap(p, n as usize);
        pc
    }
}

#[cfg(not(feature = "inline-hook"))]
mod loader {
    use super::*;
    use crate::{cstr, maps, Path};
    use core::ptr;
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
        fn getpid() -> i32;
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
            let n = unsafe { linux!(267, 78, -100isize, src, path.as_mut_ptr(), path.len(), 0, 0) };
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

    fn map_file(name: &CStr) -> Option<(u32, u64, u64)> {
        let path = core::str::from_utf8(name.to_bytes())
            .ok()?
            .strip_prefix("/proc/")?;
        let (pid, rest) = path.split_once('/')?;
        let range = rest.strip_prefix("map_files/")?;
        let (lo, hi) = range.split_once('-')?;
        let hex = |s: &str| {
            let digits = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"));
            u64::from_str_radix(digits.unwrap_or(s), 16).ok()
        };
        Some((pid.parse().ok()?, hex(lo)?, hex(hi)?))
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

    #[test]
    fn complete_map_file_names_only() {
        assert_eq!(map_file(c"/proc/0/map_files/ab-FF"), Some((0, 171, 255)));
        assert_eq!(map_file(c"/proc/0/map_files/ab-cd (deleted)"), None);
        assert_eq!(map_file(c"/proc/0/map_files/ab-"), None);
        assert_eq!(map_file(c"/proc/0/map_files/ab-10000000000000000"), None);
    }

    #[no_mangle]
    unsafe extern "C" fn bpftime_uprobe_path(name: Str, buf: *mut Path) -> Str {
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
}
#[cfg(not(feature = "inline-hook"))]
pub(super) use loader::modules;
