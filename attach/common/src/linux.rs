// SPDX-License-Identifier: MIT
include!("sys.rs");
use super::{elf, Id};
use core::ffi::CStr;

pub const O_CLOEXEC: i32 = 0x80000;

pub fn with_file<T>(path: &CStr, flags: i32, visit: impl FnOnce(i32) -> T) -> Option<T> {
    let flags = flags | O_CLOEXEC;
    let fd = unsafe { linux!(257, 56, -100isize, path.as_ptr(), flags, 0, 0, 0) } as i32;
    if fd < 0 {
        return None;
    }
    let result = visit(fd);
    unsafe { linux!(3, 57, fd, 0, 0, 0, 0, 0) };
    Some(result)
}

pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    unsafe { linux!(0, 63, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }.max(0) as usize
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
pub fn id(path: &CStr) -> Option<Id> {
    let st = stat(-100, path)?;
    let d = st[0];
    let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
    let minor = (d & 0xff) | (d >> 12 & 0xffffff00);
    Some([st[1], major, minor])
}

pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    unsafe {
        let (p, n) = with_file(path, 0, |fd| {
            let n = stat(fd, c"").map_or(0, |st| st[6] as isize);
            let p = (n >= 64).then(|| map(n as usize, 1, 2, fd as isize))?;
            (!p.is_null()).then_some((p, n as usize))
        })??;
        let bytes = core::slice::from_raw_parts(p, n);
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        let pc = elf::symbol(bytes, name.to_bytes_with_nul()).and_then(|v| bias.checked_add(v));
        munmap(p, n);
        pc
    }
}
