// SPDX-License-Identifier: MIT
use super::*;
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut};

pub fn map(len: usize, fd: isize) -> isize {
    let flags = if fd < 0 { 0x22 } else { 1 };
    unsafe { linux!(9, 222, 0, len, 3, flags, fd, 0) }
}
pub(super) unsafe fn unmap<T>(p: *mut T, len: usize) {
    linux!(11, 215, p, len, 0, 0, 0, 0);
}
pub(super) fn close(fd: isize) {
    unsafe { linux!(3, 57, fd, 0, 0, 0, 0, 0) };
}

// Private collector tables retain capacity between scans. Mapping failure
// skips the new item without losing live descriptors or existing samples.
pub(super) struct Table<T: 'static> {
    storage: Option<&'static mut [MaybeUninit<T>]>,
    len: usize,
}
// Only push extends the initialized prefix. The private mapping stays
// exclusively owned by the table until the next growth or drop.
impl<T> Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        let buf = self.storage.as_deref().unwrap_or_default();
        unsafe { buf[..self.len].assume_init_ref() }
    }
}
impl<T> DerefMut for Table<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        let buf = self.storage.as_deref_mut().unwrap_or_default();
        unsafe { buf[..self.len].assume_init_mut() }
    }
}
impl<T> Drop for Table<T> {
    fn drop(&mut self) {
        self.clear();
        if let Some(buf) = self.storage.take() {
            unsafe { unmap(buf.as_mut_ptr(), size_of_val(buf)) }
        }
    }
}
impl<T> Table<T> {
    pub fn clear(&mut self) {
        self.truncate(0);
    }
    pub fn push(&mut self, value: T) -> Option<&mut T> {
        if self.len == self.storage.as_deref().unwrap_or_default().len() {
            let cap = self.len.checked_mul(2)?.max(64);
            let bytes = core::alloc::Layout::array::<T>(cap).ok()?.size();
            let addr = map(bytes, -1);
            let ptr = (addr > 0).then_some(addr as *mut MaybeUninit<T>)?;
            // Move the initialized prefix before releasing the previous mapping.
            unsafe {
                if let Some(old) = self.storage.take() {
                    old.as_ptr().copy_to_nonoverlapping(ptr, old.len());
                    unmap(old.as_mut_ptr(), size_of_val(old));
                }
                self.storage = Some(core::slice::from_raw_parts_mut(ptr, cap));
            }
        }
        let next = self.storage.as_deref_mut()?.get_mut(self.len)?;
        self.len += 1;
        Some(next.write(value))
    }
    pub fn find_or_push(&mut self, matches: impl Fn(&T) -> bool, value: T) -> Option<&mut T> {
        match self.iter().position(matches) {
            Some(i) => self.get_mut(i),
            None => self.push(value),
        }
    }
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let mut n = 0;
        for i in 0..self.len {
            if keep(&self[i]) {
                if i != n {
                    self.swap(i, n);
                }
                n += 1;
            }
        }
        self.truncate(n);
    }
    fn truncate(&mut self, n: usize) {
        // The suffix holds exactly the removed entries, including owned fds.
        unsafe { core::ptr::drop_in_place(&mut self[n..]) };
        self.len = n;
    }
}

pub use maps::number;

#[forbid(unsafe_code)]
pub(super) fn ticks(s: &[u8]) -> Option<u64> {
    let mut fields = s
        .get(s.iter().rposition(|&b| b == b')')? + 1..)?
        .split(|&b| b == b' ')
        .filter(|v| !v.is_empty());
    Some(number(fields.nth(11)?, 10)?.wrapping_add(number(fields.next()?, 10)?))
}

fn path(pid: i32, tid: i32, file: &CStr) -> [u8; 64] {
    extern "C" {
        fn snprintf(buf: *mut u8, n: usize, fmt: Name, ...) -> i32;
    }
    let mut buf = [0; 64];
    let (out, f) = (buf.as_mut_ptr(), file.as_ptr());
    unsafe {
        if tid > 0 {
            snprintf(out, 64, c"/proc/%d/task/%d/%s".as_ptr(), pid, tid, f);
        } else {
            snprintf(out, 64, c"/proc/%d/%s".as_ptr(), pid, f);
        }
    }
    buf
}
pub struct File(isize);
impl Drop for File {
    fn drop(&mut self) {
        close(self.0)
    }
}
impl File {
    pub fn open(pid: i32, tid: i32, file: &CStr) -> Option<Self> {
        if pid == 0 {
            return Self::open_path(c"/proc");
        }
        Self::open_path(CStr::from_bytes_until_nul(&path(pid, tid, file)).ok()?)
    }
    pub fn open_path(path: &CStr) -> Option<Self> {
        let fd = unsafe { linux!(257, 56, -100isize, path.as_ptr(), 0x80000, 0, 0, 0) };
        (fd >= 0).then(|| Self(fd))
    }
    pub fn read(&self, buf: &mut [u8]) -> usize {
        let len = buf.len();
        unsafe { linux!(0, 63, self.0, buf.as_mut_ptr(), len, 0, 0, 0) }.max(0) as usize
    }
}
pub fn read<'a>(pid: i32, tid: i32, file: &CStr, buf: &'a mut [u8]) -> &'a [u8] {
    let n = File::open(pid, tid, file).map_or(0, |f| f.read(buf));
    buf.get(..n).unwrap_or_default()
}
pub(super) fn comm(pid: i32, tid: i32) -> [c_char; 16] {
    let mut buf = [0; 16];
    let n = read(pid, tid, c"comm", &mut buf[..15]).len();
    if let Some(b @ b'\n') = buf.get_mut(n.wrapping_sub(1)) {
        *b = 0
    }
    buf.map(|b| b as c_char)
}
pub fn ids(pid: i32, mut visit: impl FnMut(i32)) {
    let Some(dir) = File::open(pid, 0, c"task") else {
        return;
    };
    let mut buf = [0u8; 4096];
    loop {
        let len = buf.len();
        let n = unsafe { linux!(217, 61, dir.0, buf.as_mut_ptr(), len, 0, 0, 0) };
        let Some(mut data) = buf.get(..n as usize).filter(|_| n > 0) else {
            break;
        };
        while let Some(header) = data.first_chunk::<19>() {
            let size = u16::from_ne_bytes([header[16], header[17]]) as usize;
            let Some(name) = data.get(19..size) else {
                break;
            };
            let name = name.split(|&b| b == 0).next().unwrap_or_default();
            if let Some(id) = number(name, 10).filter(|&id| id > 0) {
                visit(id as i32)
            }
            data = &data[size..];
        }
    }
}
pub fn same_uid(pid: i32, uid: u32) -> bool {
    let mut stat = [0u32; 64];
    let p = path(pid, 0, c"");
    let rc = unsafe { linux!(262, 79, -100isize, p.as_ptr(), stat.as_mut_ptr(), 0, 0, 0) };
    rc == 0 && stat[6 + cfg!(target_arch = "x86_64") as usize] == uid
}
pub fn copy(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let len = buf.len();
    let local = [buf.as_mut_ptr() as usize, len];
    let remote = [addr as usize, len];
    let n = unsafe { linux!(310, 270, pid, local.as_ptr(), 1, remote.as_ptr(), 1, 0) };
    n == len as isize
}

// glibc tcbhead_t has two self pointers. Verify the tid offset on
// this thread and validate every candidate against the target task list.
pub(super) fn tid_offset() -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base: *const u8;
        core::arch::asm!("mov {}, fs:[0]",out(reg)base);
        if !base.is_null() && base.add(16).cast::<*const u8>().read() == base {
            let id = linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32;
            return core::iter::once(0x2d0)
                .chain((0x100..=0x600).step_by(4))
                .find(|&i| base.add(i).cast::<i32>().read() == id);
        }
    }
    None
}
