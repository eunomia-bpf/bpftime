// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Platform calls and raw views of preallocated shared storage.
#[allow(dead_code)]
pub mod abi {
    include!(concat!(env!("OUT_DIR"), "/sys_abi.rs"));
}
mod atomic;
#[cfg(target_os = "linux")]
pub mod linux;
pub(crate) mod lock;
pub mod os;
pub(crate) mod platform;
pub(crate) mod shm;
pub(crate) mod task;

unsafe extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut core::cell::Cell<i32>;
    #[cfg(not(target_os = "linux"))]
    #[link_name = "arc4random"]
    pub(crate) safe fn bloom_seed() -> u32;
    // Compiled as a weak C symbol in build.rs; native clients may supply their own.
    pub safe static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}

pub fn errno_slot() -> &'static core::cell::Cell<i32> {
    // SAFETY: libc always provides a valid thread-local errno slot.
    unsafe { &*__errno_location() }
}
#[cold]
pub fn host_errno() -> i32 {
    errno_slot().get()
}

pub use atomic::store_bytes;
pub(crate) use atomic::*;
#[cfg(target_os = "linux")]
pub use linux::raw;
pub use shm::close;
#[cfg(all(test, target_os = "linux"))]
pub(crate) use shm::span;
pub(crate) use shm::View;

// Target UAPI errno values returned through the C ABI, never host errno.
pub use abi::{
    E2BIG, EAGAIN, EBADF, EBUSY, ECANCELED, EEXIST, EFAULT, EINVAL, ENAMETOOLONG, ENOENT, ENOMEM,
    ENOSPC, ENOTSUP, EOPNOTSUPP, EOVERFLOW, EPERM,
};

#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = 0u32;
    let addr = &raw mut seed as usize;
    let rc = unsafe { crate::sys!(SYS_GETRANDOM, addr, 4, abi::GRND_NONBLOCK) };
    return_if!(rc == 4, seed);
    // Reuse the clock, sequence and stack mix when nonblocking entropy is unavailable.
    os::seed(seed.into(), addr as u64) as u32
}
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_next_multiple_of(align)
}
#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a core::sync::atomic::AtomicU64 {
    unsafe { core::sync::atomic::AtomicU64::from_ptr(p.cast_mut()) }
}
