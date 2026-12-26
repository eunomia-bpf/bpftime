// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Platform calls and raw views of preallocated shared storage.
mod atomic;
mod bpf;
pub mod elf;
pub mod maps;
#[macro_use]
pub mod raw;
#[cfg(not(target_os = "linux"))]
unsafe extern "C" {
    #[link_name = "arc4random"]
    pub(crate) safe fn bloom_seed() -> u32;
}
pub(crate) mod lock;
pub(crate) mod os;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

pub use maps::{headers, lines, number};
pub use raw::process_attach_callbacks_suppressed;

// Keep raw syscall numbers and registers out of other Linux targets.
#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = [0u8; 4];
    const GRND_NONBLOCK: usize = 1;
    return_if!(
        raw::getrandom(&mut seed, GRND_NONBLOCK) == 4,
        u32::from_ne_bytes(seed)
    );
    // Reuse the clock, sequence and stack mix when nonblocking entropy is unavailable.
    os::seed(u32::from_ne_bytes(seed).into(), seed.as_ptr() as u64) as u32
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
#[cfg(target_os = "linux")]
use bpftime_vm::AotImage;
use bpftime_vm::{AotEntry, Vm};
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

#[cfg(target_os = "linux")]
fn install_aot(vm: &mut Vm, input: &[u8]) -> Option<AotEntry> {
    let obj = crate::prog::elf::Object::parse(input)?;
    let next = obj.text.len().checked_next_multiple_of(8)?;
    let size = next.checked_add(obj.veneers().checked_mul(crate::prog::elf::VENEER)?)?;
    return_if!(size > isize::MAX as usize, None);
    let region = raw::MappedRegion::writable(size).ok()?;
    let bytes = unsafe { core::slice::from_raw_parts_mut(region.as_ptr(), size) };
    let (offset, mask) = crate::prog::elf::emit(&obj, next, bytes, |id| vm.helper_target(id))?;
    let start = region.as_ptr();
    unsafe { raw::flush_icache(start as usize, size) };
    return_if!(unsafe { raw::mprotect(start.cast(), size, 5) } != 0, None);
    let entry = unsafe { core::mem::transmute::<*mut u8, AotEntry>(start.add(offset)) };
    let image = AotImage(mask, region.leak() as *mut u8, size, raw::munmap);
    unsafe { vm.set_aot(Some((image, entry))) };
    Some(entry)
}
/// # Safety
/// If non-null, `src` must stay readable for `len` bytes through the private copy.
pub unsafe fn load_aot_object(vm: &mut Vm, src: *const u8, len: usize) -> Option<AotEntry> {
    unsafe { vm.set_aot(None) };
    #[cfg(target_os = "linux")]
    if !src.is_null() && (64..=isize::MAX as usize).contains(&len) {
        let copy = raw::MappedRegion::writable(len).ok()?;
        let input = unsafe {
            ptr::copy_nonoverlapping(src, copy.as_ptr(), len);
            core::slice::from_raw_parts(copy.as_ptr(), len)
        };
        return install_aot(vm, input);
    }
    let _ = (src, len);
    None
}
