//! Atomic helpers for raw pointers into cross-process shared memory.
//!
//! Shared-memory bytes are never viewed through Rust slices (`&[u8]` /
//! `&mut [u8]`): every access goes through `AtomicU64`/`AtomicU8` on a raw
//! pointer, so the compiler cannot insert panicking bounds checks and no
//! aliasing invariant is asserted over memory another process may mutate.
//! `Atomic*::from_ptr` keeps the (caller-guaranteed) alignment contract
//! inside precompiled core, and `wrapping_byte_add` avoids the debug-build
//! pointer-overflow assertions of `ptr::add`.
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

/// Panic-free non-overlapping byte copy.
///
/// `ptr::copy_nonoverlapping` carries null/alignment/overlap
/// `debug_assert_nounwind!` checks that survive in dev builds and pull the
/// panic handler into the archive, breaking the link-time gate. In debug
/// builds use volatile byte accesses (intrinsics without assertions); the
/// release build keeps the native optimized `copy_nonoverlapping`.
///
/// # Safety
/// Same contract as `ptr::copy_nonoverlapping`: two disjoint, valid ranges.
#[inline]
pub(crate) unsafe fn copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(debug_assertions)]
    {
        let mut off = 0usize;
        while off < len {
            dst.wrapping_byte_add(off).write_volatile(
                src.wrapping_byte_add(off).read_volatile(),
            );
            off += 1;
        }
    }
    #[cfg(not(debug_assertions))]
    ptr::copy_nonoverlapping(src, dst, len);
}

/// Acquire-load a 32-bit word at `p` (ring record headers).
///
/// # Safety
/// `p` must be valid for a 4-byte atomic read.
#[inline]
pub unsafe fn load_u32_acquire(p: *const u32) -> u32 {
    unsafe { AtomicU32::from_ptr(p as *mut u32) }.load(Ordering::Acquire)
}

/// Release-store a 32-bit word at `p`.
///
/// # Safety
/// `p` must be valid for a 4-byte atomic write.
#[inline]
pub unsafe fn store_u32_release(p: *mut u32, v: u32) {
    unsafe { AtomicU32::from_ptr(p) }.store(v, Ordering::Release)
}

/// Acquire/release exchange of a 32-bit word at `p`.
///
/// # Safety
/// `p` must be valid for a 4-byte atomic read-modify-write.
#[inline]
pub unsafe fn exchange_u32_acqrel(p: *mut u32, v: u32) -> u32 {
    unsafe { AtomicU32::from_ptr(p) }.swap(v, Ordering::AcqRel)
}

/// Acquire-load a 64-bit word at `p` (ring producer/consumer positions).
///
/// # Safety
/// `p` must be valid for an 8-byte atomic read.
#[inline]
pub unsafe fn load_u64_acquire(p: *const u64) -> u64 {
    unsafe { AtomicU64::from_ptr(p as *mut u64) }.load(Ordering::Acquire)
}

/// Release-store a 64-bit word at `p`.
///
/// # Safety
/// `p` must be valid for an 8-byte atomic write.
#[inline]
pub unsafe fn store_u64_release(p: *mut u64, v: u64) {
    unsafe { AtomicU64::from_ptr(p) }.store(v, Ordering::Release)
}

/// Atomically copy `len` bytes from shared memory at `src` into `dst`.
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` must be writable for
/// `len` bytes; the two ranges must not overlap.
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let word =
            unsafe { AtomicU64::from_ptr(src.wrapping_byte_add(off)
                        as *mut u64) }
                .load(Ordering::Acquire);
        copy_bytes((&word as *const u64).cast::<u8>(),
                   dst.wrapping_byte_add(off), 8);
        off += 8;
    }
    while off < len {
        let b = unsafe {
            AtomicU8::from_ptr(src.wrapping_byte_add(off) as *mut u8)
        }
        .load(Ordering::Acquire);
        ptr::write(dst.wrapping_byte_add(off), b);
        off += 1;
    }
}

/// Atomically copy `len` bytes from `src` into shared memory at `dst`.
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` must be writable for
/// `len` bytes; the two ranges must not overlap.
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let mut word = 0u64;
        copy_bytes(src.wrapping_byte_add(off),
                   (&mut word as *mut u64).cast::<u8>(), 8);
        unsafe { AtomicU64::from_ptr(dst.wrapping_byte_add(off) as *mut u64) }
            .store(word, Ordering::Release);
        off += 8;
    }
    while off < len {
        unsafe { AtomicU8::from_ptr(dst.wrapping_byte_add(off)) }
            .store(ptr::read(src.wrapping_byte_add(off)), Ordering::Release);
        off += 1;
    }
}

/// Atomically write `len` zero bytes into shared memory at `dst`.
///
/// # Safety
/// `dst` must be writable for `len` bytes.
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        unsafe { AtomicU64::from_ptr(dst.wrapping_byte_add(off) as *mut u64) }
            .store(0, Ordering::Release);
        off += 8;
    }
    while off < len {
        unsafe { AtomicU8::from_ptr(dst.wrapping_byte_add(off)) }
            .store(0, Ordering::Release);
        off += 1;
    }
}

/// Atomically compare `len` bytes at `a` and `b`; returns `true` when equal.
///
/// # Safety
/// `a` and `b` must each be readable for `len` bytes.
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let mut off = 0usize;
    while off + 8 <= len {
        let va = unsafe {
            AtomicU64::from_ptr(a.wrapping_byte_add(off) as *mut u64)
        }
        .load(Ordering::Acquire);
        let vb = unsafe {
            AtomicU64::from_ptr(b.wrapping_byte_add(off) as *mut u64)
        }
        .load(Ordering::Acquire);
        if va != vb {
            return false;
        }
        off += 8;
    }
    while off < len {
        let va = unsafe {
            AtomicU8::from_ptr(a.wrapping_byte_add(off) as *mut u8)
        }
        .load(Ordering::Acquire);
        let vb = unsafe {
            AtomicU8::from_ptr(b.wrapping_byte_add(off) as *mut u8)
        }
        .load(Ordering::Acquire);
        if va != vb {
            return false;
        }
        off += 1;
    }
    true
}

/// Checked round-up of `n` to the next multiple of `align`.
///
/// Returns `None` when `align` is zero/not a power of two or the result
/// overflows; never panics.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let slack = align - 1;
    // (n + align - 1) & !(align - 1), computed without panicking arithmetic.
    n.checked_add(slack).map(|v| v & !slack)
}

/// Checked `a * b + c`; returns `None` on overflow instead of panicking.
pub fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}
