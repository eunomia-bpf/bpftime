// SPDX-License-Identifier: MIT
#![no_std]
mod elf;
mod maps;
use core::ffi::{c_char, c_void, CStr};
type Addr = *mut c_void;

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { __bpftime_nostd_panic_forbidden() }
}

type Path = [u8; 4096];
type Id = [u64; 3];
type Str = *const c_char;
extern "C" {
    fn __bpftime_nostd_panic_forbidden() -> !;
    fn bpftime_file_id(path: Str, id: &mut Id) -> bool;
    fn bpftime_modules(i: usize, p: &mut Path, addrs: &mut [usize; 128], symbols: bool) -> usize;
    fn bpftime_map_elf(path: Str, size: &mut usize) -> *mut u8;
    fn munmap(p: *mut u8, size: usize) -> i32;
    fn readlink(path: Str, buf: &mut Path, len: usize) -> isize;
    fn open(path: Str, flags: i32, ...) -> i32;
    fn read(fd: i32, buf: *mut u8, len: usize) -> isize;
    fn close(fd: i32) -> i32;
}

fn id(path: &CStr) -> Option<Id> {
    let mut id = [0; 3];
    unsafe { bpftime_file_id(path.as_ptr(), &mut id) }.then_some(id)
}

#[inline(never)]
fn lines(mut visit: impl FnMut(&mut [u8]) -> bool) {
    let fd = unsafe { open(c"/proc/self/maps".as_ptr(), 0x80000) };
    if fd < 0 {
        return;
    }
    let mut buf = [0; 4608];
    let mut used = 0;
    'scan: while let Some(rest) = buf.get_mut(used..) {
        let n = unsafe { read(fd, rest.as_mut_ptr(), rest.len()) };
        if n <= 0 {
            break;
        }
        let end = used + n as usize;
        let mut start = 0;
        for i in used..end {
            if buf.get(i) == Some(&b'\n') {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    break 'scan;
                }
                start = i + 1;
            }
        }
        used = end - start;
        // The unread suffix may overlap its destination.
        unsafe { core::ptr::copy(buf.as_ptr().add(start), buf.as_mut_ptr(), used) };
    }
    unsafe { close(fd) };
}

fn lookup(name: &CStr, symbol: bool) -> usize {
    let mut path = [0; 4096];
    if symbol || !name.is_empty() {
        unsafe { readlink(c"/proc/self/exe".as_ptr(), &mut path, 4095) };
    }
    let mut addrs = [0; 128];
    let mut skip = 0;
    loop {
        if skip > 0 {
            path[0] = 0;
        }
        let n = unsafe { bpftime_modules(skip, &mut path, &mut addrs, symbol) };
        if n == 0 {
            return 0;
        }
        skip += n;
        let names = path.split_inclusive(|&b| b == 0);
        for (&base, bytes) in addrs.iter().take(n).zip(names) {
            let p = CStr::from_bytes_with_nul(bytes).unwrap_or(c"");
            if symbol {
                let mut size = 0;
                let ptr = unsafe { bpftime_map_elf(p.as_ptr(), &mut size) };
                if ptr.is_null() {
                    continue;
                }
                let data = unsafe { core::slice::from_raw_parts(ptr, size) };
                let value = elf::symbol(data, name.to_bytes_with_nul());
                unsafe { munmap(ptr, size) };
                if let Some(addr) = value.and_then(|v| base.checked_add(v)) {
                    return addr;
                }
            } else if name.is_empty() || maps::matches(p, name) {
                return base;
            }
        }
    }
}

unsafe fn cstr<'a>(name: Str) -> &'a CStr {
    if name.is_null() {
        c""
    } else {
        CStr::from_ptr(name)
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_local_symbol(name: Str) -> Addr {
    if name.is_null() {
        core::ptr::null_mut()
    } else {
        lookup(CStr::from_ptr(name), true) as Addr
    }
}

#[no_mangle]
unsafe extern "C" fn get_module_base_addr(name: Str) -> Addr {
    lookup(cstr(name), false) as Addr
}

#[no_mangle]
unsafe extern "C" fn bpftime_mapped_path(lo: u64, hi: u64, buf: *mut Path) -> bool {
    lo < hi && buf.as_mut().is_some_and(|out| maps::resolve(lo, hi, out))
}

#[no_mangle]
unsafe extern "C" fn resolve_function_addr_by_module_offset(name: Str, offset: usize) -> Addr {
    maps::offset(cstr(name), offset).unwrap_or(0) as Addr
}

#[no_mangle]
unsafe extern "C" fn module_mapped_extent(name: Str) -> usize {
    maps::ranges(cstr(name), None)
}

#[no_mangle]
unsafe extern "C" fn module_contains_address(name: Str, addr: usize) -> bool {
    maps::ranges(cstr(name), Some(addr)) != 0
}
