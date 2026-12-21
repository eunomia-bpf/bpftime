// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "uprobe")]
mod elf;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "text-segment", test)
))]
#[path = "../text_segment_transformer/src/executable.rs"]
mod executable;
#[cfg(any(feature = "frida", test))]
mod frida_uprobe;
#[cfg(feature = "inline-hook")]
mod inline_hook;
#[cfg(feature = "uprobe")]
mod maps;
#[cfg(feature = "syscall-trace")]
mod syscall_ffi;
#[cfg(feature = "syscall-trace")]
mod syscall_table;
#[cfg(feature = "syscall-trace")]
mod syscall_trace;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "text-segment", test)
))]
#[path = "../text_segment_transformer/src/trampoline.rs"]
mod trampoline;
#[cfg(all(target_os = "linux", feature = "text-segment", not(test)))]
#[path = "../text_segment_transformer/src/lib.rs"]
mod transformer;
#[cfg(feature = "uprobe")]
use core::ffi::CStr;
pub type Addr = *mut core::ffi::c_void;
pub type Str = *const core::ffi::c_char;

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { __bpftime_nostd_panic_forbidden() }
}

#[cfg(feature = "uprobe")]
type Path = [u8; 4096];
#[cfg(feature = "uprobe")]
type Id = [u64; 3];
extern "C" {
    fn __bpftime_nostd_panic_forbidden() -> !;
}

#[cfg(any(
    feature = "uprobe",
    feature = "syscall-trace",
    all(feature = "text-segment", target_arch = "x86_64")
))]
extern "C" {
    fn open(path: Str, flags: i32, ...) -> i32;
    fn read(fd: i32, buf: Addr, len: usize) -> isize;
    fn close(fd: i32) -> i32;
}

#[cfg(feature = "uprobe")]
extern "C" {
    #[cfg(not(feature = "inline-hook"))]
    fn bpftime_file_id(path: Str, id: &mut Id) -> bool;
    #[cfg(not(feature = "inline-hook"))]
    fn bpftime_modules(
        i: usize,
        p: *mut u8,
        len: usize,
        addrs: *mut usize,
        count: usize,
        symbols: bool,
    ) -> usize;
    #[cfg(not(feature = "inline-hook"))]
    fn bpftime_map_elf(path: Str, size: &mut usize) -> *mut u8;
    fn munmap(p: *mut u8, size: usize) -> i32;
    fn mmap(p: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: isize) -> *mut u8;
}
#[cfg(feature = "inline-hook")]
use inline_hook::{id, lookup};
#[cfg(all(feature = "uprobe", not(feature = "inline-hook")))]
fn id(path: &CStr) -> Option<Id> {
    let mut id = [0; 3];
    unsafe { bpftime_file_id(path.as_ptr(), &mut id) }.then_some(id)
}

// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[cfg(any(
    feature = "uprobe",
    all(feature = "text-segment", target_arch = "x86_64")
))]
#[inline(never)]
fn lines<const N: usize>(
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
            if buf.get(i) == Some(&b'\n') {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    return;
                }
                start = i + 1;
            }
        }
        if start == 0 && end == buf.len() {
            if visit(&mut buf) {
                return;
            }
            used = 0;
        } else if start <= end && end <= buf.len() {
            used = end - start;
            if start != 0 && used != 0 {
                buf.copy_within(start..end, 0);
            }
        }
    }
}

#[cfg(any(
    feature = "uprobe",
    all(feature = "text-segment", target_arch = "x86_64")
))]
fn read_maps<const N: usize>(visit: impl FnMut(&mut [u8]) -> bool) {
    let fd = unsafe { open(c"/proc/self/maps".as_ptr(), 0x80000) };
    if fd >= 0 {
        lines::<N>(
            |buf| unsafe { read(fd, buf.as_mut_ptr().cast(), buf.len()).max(0) as usize },
            visit,
        );
        unsafe { close(fd) };
    }
}

// Retry an unusually long module name outside the loader lock. Most
// batches fit on the stack and need no mapping.
#[cfg(feature = "uprobe")]
struct LongPath(*mut u8);
#[cfg(feature = "uprobe")]
impl LongPath {
    fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_null() {
            // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS.
            let p = unsafe { mmap(core::ptr::null_mut(), 4096, 3, 0x22, -1, 0) };
            if p as isize == -1 {
                return None;
            }
            self.0 = p;
        }
        unsafe { self.0.cast::<Path>().as_mut() }
    }
}
#[cfg(feature = "uprobe")]
impl Drop for LongPath {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { munmap(self.0, 4096) };
        }
    }
}

#[cfg(all(feature = "uprobe", not(feature = "inline-hook")))]
fn lookup(name: &CStr, symbol: bool) -> usize {
    let mut small = [0; 512];
    let mut path = &mut small[..];
    let mut large = LongPath(core::ptr::null_mut());
    let mut addrs = [0; 16];
    let mut skip = 0;
    loop {
        let n = unsafe {
            bpftime_modules(
                skip,
                path.as_mut_ptr(),
                path.len(),
                addrs.as_mut_ptr(),
                addrs.len(),
                symbol,
            )
        };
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

#[cfg(feature = "uprobe")]
unsafe fn cstr<'a>(name: Str) -> &'a CStr {
    if name.is_null() {
        c""
    } else {
        CStr::from_ptr(name)
    }
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn bpftime_local_symbol(name: Str) -> Addr {
    if name.is_null() {
        core::ptr::null_mut()
    } else {
        lookup(CStr::from_ptr(name), true) as Addr
    }
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn get_module_base_addr(name: Str) -> Addr {
    lookup(cstr(name), false) as Addr
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn bpftime_mapped_path(lo: u64, hi: u64, buf: *mut Path) -> bool {
    lo < hi && buf.as_mut().is_some_and(|out| maps::resolve(lo, hi, out))
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn resolve_function_addr_by_module_offset(name: Str, offset: usize) -> Addr {
    maps::offset(cstr(name), offset).unwrap_or(0) as Addr
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn module_mapped_extent(name: Str) -> usize {
    maps::ranges(cstr(name), None)
}

#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn module_contains_address(name: Str, addr: usize) -> bool {
    maps::ranges(cstr(name), Some(addr)) != 0
}

#[cfg(feature = "uprobe")]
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
