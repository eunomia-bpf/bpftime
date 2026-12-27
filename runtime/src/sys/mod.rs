// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Platform calls and raw views of preallocated shared storage.
mod atomic;
mod bpf;
unsafe extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut core::cell::Cell<i32>;
    #[cfg(not(target_os = "linux"))]
    #[link_name = "arc4random"]
    pub(crate) safe fn bloom_seed() -> u32;
}

pub fn errno_slot() -> &'static core::cell::Cell<i32> {
    // SAFETY: libc always provides a valid thread-local errno slot.
    unsafe { &*__errno_location() }
}

#[cold]
pub fn host_errno() -> i32 {
    errno_slot().get()
}

// Native clients can supply the suppression flag declared in attach_callback.h.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .bss",
    ".weak process_attach_callbacks_suppressed",
    "process_attach_callbacks_suppressed: .zero 1",
    ".popsection"
);
#[cfg(target_os = "macos")]
core::arch::global_asm!(
    ".zerofill __DATA,__bss,_process_attach_callbacks_suppressed,1,0",
    ".globl _process_attach_callbacks_suppressed"
);
unsafe extern "C" {
    pub safe static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}
#[cfg(target_os = "linux")]
pub mod linux;
pub(crate) mod lock;
pub mod os;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

#[cfg(target_os = "linux")]
pub use linux::raw;

// Keep raw syscall numbers and registers out of other Linux targets.
#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = 0u32;
    const GRND_NONBLOCK: usize = 1;
    let addr = &raw mut seed as usize;
    let rc = unsafe { crate::linux!(318, 278, addr, 4, GRND_NONBLOCK, 0, 0, 0) };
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

use core::sync::atomic::AtomicU64;
#[cfg(test)]
pub(crate) use shm::span;
pub(crate) use shm::View;
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_next_multiple_of(align)
}
#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    unsafe { AtomicU64::from_ptr(p.cast_mut()) }
}
