//! Atomic raw-pointer helpers for cross-process shared memory.
//!
//! Shared-memory regions are never turned into `&[u8]` / `&mut [u8]`: every
//! access goes through raw pointers and atomics so the borrow checker never
//! assumes exclusive ownership of memory that another process maps.

use core::ptr;
use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Atomically copy `len` bytes from shared `src` into local `dst`.
///
/// Full words use relaxed-acquire `AtomicU64` loads and the tail uses
/// `AtomicU8` loads, so a torn word from a concurrent writer cannot be read.
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` writable for `len` bytes;
/// the two ranges must not overlap.
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let words = len / 8;
    for i in 0..words {
        let v = AtomicU64::from_ptr(src.add(i * 8) as *mut u64).load(Ordering::Acquire);
        ptr::write_unaligned(dst.add(i * 8) as *mut u64, v);
    }
    for i in (words * 8)..len {
        let v = AtomicU8::from_ptr(src.add(i) as *mut u8).load(Ordering::Acquire);
        ptr::write(dst.add(i), v);
    }
}

/// Atomically copy `len` bytes from local `src` into shared `dst`.
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` writable for `len` bytes;
/// the two ranges must not overlap.
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let words = len / 8;
    for i in 0..words {
        let v = ptr::read_unaligned(src.add(i * 8) as *const u64);
        AtomicU64::from_ptr(dst.add(i * 8) as *mut u64).store(v, Ordering::Release);
    }
    for i in (words * 8)..len {
        let v = ptr::read(src.add(i));
        AtomicU8::from_ptr(dst.add(i)).store(v, Ordering::Release);
    }
}

/// Atomically zero `len` bytes of shared memory.
///
/// # Safety
/// `dst` must be writable for `len` bytes.
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    let words = len / 8;
    for i in 0..words {
        AtomicU64::from_ptr(dst.add(i * 8) as *mut u64).store(0, Ordering::Release);
    }
    for i in (words * 8)..len {
        AtomicU8::from_ptr(dst.add(i)).store(0, Ordering::Release);
    }
}

/// Atomically compare two byte ranges of equal length.
///
/// # Safety
/// `a` and `b` must each be readable for `len` bytes.
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let words = len / 8;
    for i in 0..words {
        let va = AtomicU64::from_ptr(a.add(i * 8) as *mut u64).load(Ordering::Acquire);
        let vb = AtomicU64::from_ptr(b.add(i * 8) as *mut u64).load(Ordering::Acquire);
        if va != vb {
            return false;
        }
    }
    for i in (words * 8)..len {
        let va = AtomicU8::from_ptr(a.add(i) as *mut u8).load(Ordering::Acquire);
        let vb = AtomicU8::from_ptr(b.add(i) as *mut u8).load(Ordering::Acquire);
        if va != vb {
            return false;
        }
    }
    true
}

/// Round `n` up to `align`, returning `None` on overflow or a zero/non-power
/// of-two alignment. Never panics.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    let mask = align - 1;
    n.checked_add(mask).map(|v| v & !mask)
}

/// Evaluate `a * b + c` with checked arithmetic, returning `None` on overflow.
pub fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}
