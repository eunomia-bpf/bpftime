// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Platform calls and raw views of preallocated shared storage.
mod atomic;
mod bpf;
unsafe extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    pub(crate) fn errno() -> *const i32;
    #[cfg(not(target_os = "linux"))]
    #[link_name = "arc4random"]
    pub(crate) safe fn bloom_seed() -> u32;
}
pub(crate) mod lock;
pub(crate) mod os;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

#[cfg(target_os = "linux")]
pub(crate) use bpftime_attach_common::sys::raw;

// Keep raw syscall numbers and registers out of other Linux targets.
#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = 0u32;
    const GRND_NONBLOCK: usize = 1;
    let addr = &raw mut seed as usize;
    let rc = unsafe { bpftime_attach_common::linux!(318, 278, addr, 4, GRND_NONBLOCK, 0, 0, 0) };
    return_if!(rc == 4, seed);
    // Reuse the clock, sequence and stack mix when nonblocking entropy is unavailable.
    os::seed(seed.into(), addr as u64) as u32
}

// Linux UAPI errno values returned through the C ABI, never host errno.
pub const EPERM: i64 = 1;
pub const ENOENT: i64 = 2;
pub const E2BIG: i64 = 7;
pub const EBADF: i32 = 9;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EFAULT: i64 = 14;
pub const EBUSY: i64 = 16;
pub const ECANCELED: i32 = if cfg!(target_os = "macos") { 89 } else { 125 };
pub const ENAMETOOLONG: i32 = if cfg!(target_os = "macos") { 63 } else { 36 };
pub const EEXIST: i64 = 17;
pub const EINVAL: i64 = 22;
pub const ENOSPC: i64 = 28;
pub const ENOTSUP: i64 = if cfg!(target_os = "macos") { 45 } else { 95 };
pub const EOPNOTSUPP: i64 = if cfg!(target_os = "macos") { 102 } else { 95 };

pub(crate) mod shm;
pub(crate) mod task;

use crate::map::{Data, Key};
use core::{ptr, sync::atomic::AtomicU64};
#[cfg(test)]
pub(crate) use shm::span;
pub(crate) use shm::View;

impl crate::shm::ring::Ring {
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[inline]
    pub unsafe fn write(&self, base: Data, pos: u64, src: Key, len: usize) {
        return_if!(len == 0);
        let (off, first) = self.span(pos);
        unsafe { ptr::copy_nonoverlapping(src, base.add(off), len.min(first)) };
        if len > first {
            unsafe { ptr::copy_nonoverlapping(src.add(first), base, len - first) };
        }
    }
}
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_next_multiple_of(align)
}
#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    unsafe { AtomicU64::from_ptr(p.cast_mut()) }
}
