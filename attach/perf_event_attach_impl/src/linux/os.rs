// SPDX-License-Identifier: MIT
use super::*;
use core::ops::{Deref, DerefMut};

pub(super) const fn nr(x86: i64, arm: i64) -> i64 {
    [x86, arm][cfg!(target_arch = "aarch64") as usize]
}
pub(super) unsafe fn call(n: i64, a: i64, b: i64, c: i64) -> i64 {
    raw(n, a, b, c, 0, 0, 0)
}
pub(super) unsafe fn map(len: usize, fd: i64) -> i64 {
    let flags = if fd < 0 { 0x22 } else { 1 };
    raw(nr(9, 222), 0, len as i64, 3, flags, fd, 0)
}
pub(super) unsafe fn unmap<T>(p: *mut T, len: usize) {
    if !p.is_null() {
        call(nr(11, 215), p as i64, len as i64, 0);
    }
}
pub(super) unsafe fn close(fd: i64) {
    call(nr(3, 57), fd, 0, 0);
}

// Private collector tables retain capacity between scans. Mapping failure
// skips the new item without losing live descriptors or existing samples.
pub(super) struct Table<T> {
    ptr: *mut T,
    pub len: usize,
    cap: usize,
}
impl<T> Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        let slice = core::ptr::slice_from_raw_parts(self.ptr, self.len);
        unsafe { slice.as_ref().unwrap_or_default() }
    }
}
impl<T> DerefMut for Table<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        let slice = core::ptr::slice_from_raw_parts_mut(self.ptr, self.len);
        unsafe { slice.as_mut().unwrap_or_default() }
    }
}
impl<T> Drop for Table<T> {
    fn drop(&mut self) {
        unsafe { unmap(self.ptr, self.cap * size_of::<T>()) }
    }
}
impl<T: Copy> Table<T> {
    pub fn push(&mut self, value: T) -> bool {
        unsafe {
            if self.len == self.cap {
                let cap = (self.cap * 2).max(64);
                let p = map(cap * size_of::<T>(), -1);
                if p <= 0 {
                    return false;
                }
                let dst = p as *mut T;
                if self.len != 0 {
                    self.ptr.copy_to_nonoverlapping(dst, self.len);
                }
                unmap(self.ptr, self.cap * size_of::<T>());
                self.ptr = dst;
                self.cap = cap;
            }
            self.ptr.add(self.len).write(value);
            self.len += 1;
            true
        }
    }
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let mut n = 0;
        for i in 0..self.len {
            let v = unsafe { *self.ptr.add(i) };
            if keep(&v) {
                unsafe { self.ptr.add(n).write(v) }
                n += 1;
            }
        }
        self.len = n;
    }
}

pub(super) fn number(s: &[u8], base: u64) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    s.iter().try_fold(0u64, |v, &b| {
        v.checked_mul(base)?
            .checked_add((b as char).to_digit(base as u32)? as u64)
    })
}

pub(super) fn ticks(s: &[u8]) -> Option<u64> {
    let mut fields = s
        .get(s.iter().rposition(|&b| b == b')')? + 1..)?
        .split(|&b| b == b' ')
        .filter(|v| !v.is_empty());
    Some(number(fields.nth(11)?, 10)?.wrapping_add(number(fields.next()?, 10)?))
}

pub(super) unsafe fn path(pid: i32, tid: i32, file: &CStr) -> [c_char; 64] {
    extern "C" {
        fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> i32;
    }
    let mut buf = [0; 64];
    let (out, f) = (buf.as_mut_ptr(), file.as_ptr());
    if tid > 0 {
        snprintf(out, 64, c"/proc/%d/task/%d/%s".as_ptr(), pid, tid, f);
    } else {
        snprintf(out, 64, c"/proc/%d/%s".as_ptr(), pid, f);
    }
    buf
}
pub(super) struct File(i64);
impl Drop for File {
    fn drop(&mut self) {
        unsafe { close(self.0) }
    }
}
impl File {
    pub unsafe fn open(p: *const c_char) -> Option<Self> {
        let fd = call(nr(257, 56), -100, p as i64, 0x80000);
        (fd >= 0).then(|| Self(fd))
    }
    pub unsafe fn read(&self, buf: &mut [u8]) -> usize {
        call(nr(0, 63), self.0, buf.as_mut_ptr() as i64, buf.len() as i64).max(0) as usize
    }
}
pub(super) unsafe fn read<'a>(pid: i32, tid: i32, file: &CStr, buf: &'a mut [u8]) -> &'a [u8] {
    let n = File::open(path(pid, tid, file).as_ptr()).map_or(0, |f| f.read(buf));
    buf.get(..n).unwrap_or_default()
}
pub(super) unsafe fn comm(pid: i32, tid: i32) -> [c_char; 16] {
    let mut buf = [0; 16];
    let n = read(pid, tid, c"comm", &mut buf[..15]).len();
    if let Some(b @ b'\n') = buf.get_mut(n.wrapping_sub(1)) {
        *b = 0
    }
    buf.map(|b| b as c_char)
}
pub(super) unsafe fn ids(pid: i32, mut visit: impl FnMut(i32)) {
    let p = path(pid, 0, c"task");
    let root = c"/proc".as_ptr();
    let dir = if pid == 0 { root } else { p.as_ptr() };
    let Some(dir) = File::open(dir) else { return };
    let mut buf = [0u8; 4096];
    loop {
        let n = call(nr(217, 61), dir.0, buf.as_mut_ptr() as i64, 4096);
        let Some(mut data) = buf.get(..n as usize).filter(|_| n > 0) else {
            break;
        };
        while let Some(&[lo, hi]) = data.get(16..18).and_then(|s| s.first_chunk()) {
            let size = u16::from_ne_bytes([lo, hi]) as usize;
            let Some(name) = data.get(19..size) else {
                break;
            };
            if let Some(id) = name.split(|&b| b == 0).next().and_then(|s| number(s, 10)) {
                if id > 0 {
                    visit(id as i32)
                }
            }
            data = data.get(size..).unwrap_or_default();
        }
    }
}
pub(super) unsafe fn same_uid(pid: i32, uid: u32) -> bool {
    let mut stat = [0u32; 64];
    let p = path(pid, 0, c"");
    let out = stat.as_mut_ptr() as i64;
    call(nr(262, 79), -100, p.as_ptr() as i64, out) == 0 && stat[nr(7, 6) as usize] == uid
}
pub(super) unsafe fn copy(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let len = buf.len();
    let local = [buf.as_mut_ptr() as usize, len];
    let remote = [addr as usize, len];
    let (a, b) = (local.as_ptr() as i64, remote.as_ptr() as i64);
    raw(nr(310, 270), pid.into(), a, 1, b, 1, 0) == len as i64
}
