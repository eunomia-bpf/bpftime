//! Shared-memory atomic byte helpers.
//!
//! Every helper works on raw pointers: callers must guarantee that the memory
//! behind `dst`/`src` is valid, mapped in every participating process, and (for
//! the word-stride fast paths) aligned to the word size. No `&[u8]` or
//! `&mut [u8]` reference is ever constructed over cross-process shared memory,
//! so a borrowed slice cannot outlive a remap or cross an allocation boundary.
//!
//! The 64/32/8-bit stride order matches the C++ side's word-wise accesses, so a
//! lock-free reader never mixes access widths with a concurrent writer.

use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// `a * b + c`, returning `None` on overflow instead of wrapping or panicking.
pub fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}

/// Round `n` up to a power-of-two `align`; `None` if `align` is zero, not a
/// power of two, or the rounded value overflows `usize`.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 || (align & (align.wrapping_sub(1))) != 0 {
        return None;
    }
    let mask = align - 1;
    n.checked_add(mask).map(|v| v & !mask)
}

/// Atomically copy `len` bytes from shared-memory `src` into caller-local
/// `dst`. Word strides are relaxed atomic loads; the tail is byte-wise.
///
/// # Safety
/// `src..src + len` must be readable shared memory and `dst..dst + len` must
/// be writable local memory.
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let word = (*src.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed);
        (dst.add(off) as *mut u64).write_unaligned(word);
        off += 8;
    }
    if off + 4 <= len {
        let word = (*src.add(off).cast::<core::sync::atomic::AtomicU32>())
            .load(Ordering::Relaxed);
        (dst.add(off) as *mut u32).write_unaligned(word);
        off += 4;
    }
    while off < len {
        let byte = (*src.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        dst.add(off).write(byte);
        off += 1;
    }
}

/// Atomically copy `len` bytes from caller-local `src` into shared-memory
/// `dst`. Word strides are relaxed atomic stores; the tail is byte-wise.
///
/// # Safety
/// `src..src + len` must be readable local memory and `dst..dst + len` must
/// be writable shared memory.
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let word = (src.add(off) as *const u64).read_unaligned();
        (*dst.add(off).cast::<AtomicU64>()).store(word, Ordering::Relaxed);
        off += 8;
    }
    if off + 4 <= len {
        let word = (src.add(off) as *const u32).read_unaligned();
        (*dst.add(off).cast::<core::sync::atomic::AtomicU32>())
            .store(word, Ordering::Relaxed);
        off += 4;
    }
    while off < len {
        (*dst.add(off).cast::<AtomicU8>()).store(*src.add(off), Ordering::Relaxed);
        off += 1;
    }
}

/// Atomically zero `len` bytes of shared-memory `dst`.
///
/// # Safety
/// `dst..dst + len` must be writable shared memory.
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        (*dst.add(off).cast::<AtomicU64>()).store(0, Ordering::Relaxed);
        off += 8;
    }
    if off + 4 <= len {
        (*dst.add(off).cast::<core::sync::atomic::AtomicU32>())
            .store(0, Ordering::Relaxed);
        off += 4;
    }
    while off < len {
        (*dst.add(off).cast::<AtomicU8>()).store(0, Ordering::Relaxed);
        off += 1;
    }
}

/// Compare `len` bytes behind two raw pointers with relaxed atomic loads.
/// Returns `true` when every byte is equal.
///
/// # Safety
/// `a..a + len` and `b..b + len` must both be readable memory.
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let mut off = 0usize;
    while off + 8 <= len {
        let wa = (*a.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed);
        let wb = (*b.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed);
        if wa != wb {
            return false;
        }
        off += 8;
    }
    if off + 4 <= len {
        let wa = (*a.add(off).cast::<core::sync::atomic::AtomicU32>())
            .load(Ordering::Relaxed);
        let wb = (*b.add(off).cast::<core::sync::atomic::AtomicU32>())
            .load(Ordering::Relaxed);
        if wa != wb {
            return false;
        }
        off += 4;
    }
    while off < len {
        let ba = (*a.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        let bb = (*b.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        if ba != bb {
            return false;
        }
        off += 1;
    }
    true
}
