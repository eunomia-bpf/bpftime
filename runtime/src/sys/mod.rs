// SPDX-License-Identifier: MIT
//! Platform calls and raw views of preallocated shared storage.
use core::ptr;
mod atomic;
mod bpf;
pub(crate) mod log;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

// Linux UAPI errno values returned through the C ABI, never host errno.
pub const EPERM: i64 = 1;
pub const ENOENT: i64 = 2;
pub const E2BIG: i64 = 7;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EBUSY: i64 = 16;
pub const EEXIST: i64 = 17;
pub const EINVAL: i64 = 22;
pub const ENOSPC: i64 = 28;
pub const ENOTSUP: i64 = if cfg!(target_os = "macos") { 45 } else { 95 };
pub const EOPNOTSUPP: i64 = if cfg!(target_os = "macos") { 102 } else { 95 };

/// Record the negative code when the caller requested one, then return null.
#[inline(always)]
pub unsafe fn fail(err_out: *mut i32, code: i64) -> *mut u8 {
    if !err_out.is_null() {
        err_out.write(code as i32);
    }
    ptr::null_mut()
}

/// Read a four-byte key; a null key yields u32::MAX to restart iteration.
#[inline(always)]
pub unsafe fn read_key(key: *const u8) -> u32 {
    if key.is_null() {
        u32::MAX
    } else {
        key.cast::<u32>().read_unaligned()
    }
}

/// Address relative to a flat SHM header. The caller validates the layout
/// before accessing the returned pointer.
#[inline(always)]
pub fn offset<T>(header: &T, bytes: usize) -> *mut u8 {
    ptr::from_ref(header)
        .cast_mut()
        .cast::<u8>()
        .wrapping_add(bytes)
}

impl crate::shm::ring::Ring {
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[inline]
    pub unsafe fn write(&self, base: *mut u8, pos: u64, src: *const u8, len: usize) {
        let (off, first) = self.span(pos);
        if len <= first {
            ptr::copy_nonoverlapping(src, base.add(off), len);
        } else {
            Self::write_split(base, off, src, len, first);
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn write_split(base: *mut u8, off: usize, src: *const u8, len: usize, first: usize) {
        ptr::copy_nonoverlapping(src, base.add(off), first);
        ptr::copy_nonoverlapping(src.add(first), base, len - first);
    }
}

// Only these LP64 stat layouts are supported by the segment mapper.
#[cfg(all(
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "macos"),
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]
pub(crate) mod shm;
