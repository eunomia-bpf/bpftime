// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{elf, Id, Path};
pub use crate::sys::{
    invoke, raw, Hook, MappedRegion, OwnedFd, EBUSY, EEXIST, EINVAL, EIO, ENOENT, ENOMEM, ENOSPC,
    ENOSYS, EOPNOTSUPP,
};
use core::ffi::CStr;

pub const O_CLOEXEC: i32 = 0x80000;

extern "C" {
    fn dlopen(path: super::Str, flags: i32) -> super::Addr;
    fn dlclose(handle: super::Addr) -> i32;
}

pub struct DlHandle(super::Addr);

// SAFETY: The loader reference is process-wide. Only the loader accesses
// the opaque pointer, and Drop releases the reference exactly once.
unsafe impl Send for DlHandle {}
unsafe impl Sync for DlHandle {}

impl DlHandle {
    /// # Safety
    /// The library must be safe to initialize here and unload on any thread.
    pub unsafe fn open(path: &CStr, flags: i32) -> Option<Self> {
        unsafe { Self::from_raw(dlopen(path.as_ptr(), flags)) }
    }

    /// # Safety
    /// Transfer one successful dlopen reference, or pass null on failure.
    /// The library must be safe to unload on any thread.
    pub unsafe fn from_raw(handle: super::Addr) -> Option<Self> {
        (!handle.is_null()).then(|| Self(handle))
    }
    pub fn as_raw(&self) -> super::Addr {
        self.0
    }
}
impl Drop for DlHandle {
    fn drop(&mut self) {
        unsafe { dlclose(self.0) };
    }
}

impl OwnedFd {
    pub fn open(path: &CStr, flags: i32) -> Option<Self> {
        let flags = flags | O_CLOEXEC;
        let p = path.as_ptr();
        unsafe { Self::from_raw(linux!(257, 56, -100isize, p, flags, 0, 0, 0) as i32) }
    }
    pub fn read(&self, buf: &mut [u8]) -> usize {
        read(self.as_raw(), buf)
    }
}

pub fn with_file<T>(path: &CStr, flags: i32, visit: impl FnOnce(i32) -> T) -> Option<T> {
    OwnedFd::open(path, flags).map(|fd| visit(fd.as_raw()))
}

pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    unsafe { linux!(0, 63, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }.max(0) as usize
}

// Retry an unusually long module name outside the loader lock. Most
// batches fit on the stack and need no mapping.
#[derive(Default)]
pub struct LongPath(Option<MappedRegion>);
impl LongPath {
    pub fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_none() {
            self.0 = MappedRegion::writable(size_of::<Path>()).ok();
        }
        // Private anonymous storage, borrowed only until the next mutable access.
        unsafe { self.0.as_ref()?.as_ptr().cast::<Path>().as_mut() }
    }
}

// LP64 newfstatat: dev, ino and size are at byte offsets 0, 8 and 48.
pub fn stat(fd: i32, path: &CStr) -> Option<[u64; 18]> {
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
    // The private view outlives the file but not its mapping.
    unsafe {
        let fd = OwnedFd::open(path, 0)?;
        let len = stat(fd.as_raw(), c"")?[6] as usize;
        (64..=isize::MAX as usize).contains(&len).then_some(())?;
        let map = MappedRegion::map(0, len, 1, 2, fd.as_raw())?;
        drop(fd);
        let ptr = core::ptr::NonNull::new(map.as_ptr())?;
        let bytes = core::slice::from_raw_parts(ptr.as_ptr(), len);
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        bias.checked_add(elf::symbol(bytes, name.to_bytes_with_nul())?)
    }
}
