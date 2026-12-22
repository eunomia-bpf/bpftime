// SPDX-License-Identifier: MIT
//! Platform calls and raw views of preallocated shared storage.
use core::{marker::PhantomData, ptr};
mod atomic;
mod bpf;
extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    pub(crate) fn errno() -> *const i32;
}
pub(crate) mod helpers;
pub(crate) mod lock;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

// Helper memory transfers and procfs lookups must return kernel errors
// directly, including on the first call from a host callback.
#[cfg(target_os = "linux")]
#[inline(always)]
pub(crate) unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
    // build.rs rejects unsupported targets before compiling this module.
    let rc: isize;
    #[cfg(target_arch = "x86_64")]
    core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") a,
        in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
        lateout("rcx") _, lateout("r11") _);
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") a => rc,
        in("x1") b, in("x2") c, in("x3") d, in("x4") e, in("x5") f);
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!("ecall", in("a7") nr, inlateout("a0") a => rc,
        in("a1") b, in("a2") c, in("a3") d, in("a4") e, in("a5") f);
    rc
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn bloom_seed() -> u32 {
    extern "C" {
        fn arc4random() -> u32;
    }
    unsafe { arc4random() }
}

// Keep raw syscall numbers and registers out of other Linux targets.
#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = 0u32;
    unsafe {
        const GRND_NONBLOCK: usize = 1;
        let nr = if crate::sys::helpers::X86 { 318 } else { 278 };
        let rc = raw(nr, [&raw mut seed as usize, 4, GRND_NONBLOCK, 0, 0, 0]);
        return_if!(rc == 4, seed);
    }
    // Reuse the clock, sequence and stack mix when nonblocking entropy is unavailable.
    crate::prog::helpers::algorithms::seed(seed.into(), &raw mut seed as usize as u64) as u32
}

// Linux UAPI errno values returned through the C ABI, never host errno.
pub const EPERM: i64 = 1;
pub const ENOENT: i64 = 2;
pub const E2BIG: i64 = 7;
pub const EBADF: i32 = 9;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EBUSY: i64 = 16;
pub const ECANCELED: i32 = if cfg!(target_os = "macos") { 89 } else { 125 };
pub const ENAMETOOLONG: i32 = if cfg!(target_os = "macos") { 63 } else { 36 };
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
    return_if!(key.is_null(), u32::MAX);
    key.cast::<u32>().read_unaligned()
}

/// Retain the allocation pointer: a borrow of the header covers only the header.
pub(crate) struct View<'a, T>(ptr::NonNull<T>, PhantomData<&'a T>);
impl<T> View<'_, T> {
    /// # Safety
    /// A non-null base must point to a live map with an aligned, valid shared header
    /// and its trailing storage for the lifetime of the view.
    pub(crate) unsafe fn new(base: *mut u8) -> Option<Self> {
        Some(Self(ptr::NonNull::new(base.cast())?, PhantomData))
    }
    /// # Safety
    /// The layout must reserve len aligned, initialized U elements here
    /// with shared access valid for the lifetime of this borrow.
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> &[U] {
        core::slice::from_raw_parts(self.offset(offset).cast(), len)
    }
    pub(crate) fn offset(&self, bytes: usize) -> *mut u8 {
        self.0.as_ptr().wrapping_byte_add(bytes).cast()
    }
}
impl<T> core::ops::Deref for View<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: new requires a valid, aligned header for the view lifetime.
        // Keep its alignment visible to the atomic copy paths.
        unsafe {
            core::hint::assert_unchecked(self.0.as_ptr().is_aligned());
            self.0.as_ref()
        }
    }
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
pub(crate) mod shm;
pub(crate) mod tail;
pub(crate) mod task;
