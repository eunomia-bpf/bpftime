/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
//! Lock-free raw-pointer byte helpers for cross-process shared memory.
//!
//! Every routine operates on `*u8` only: no `&[u8]` / `&mut [u8]` reference is
//! ever built over shared memory, so aliasing rules are never violated when
//! several processes map the same pages. All accesses go through atomics; the
//! tail that is smaller than `u64` uses single-byte atomics.

use core::ptr;
use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Number of bytes transferred per wide atomic access.
const WORD: usize = core::mem::size_of::<u64>();

/// Copy `len` bytes from shared/raw `src` into `dst` using only atomic loads
/// (acquire for the wide words, relaxed for the tail). `dst` is a private
/// buffer, so the final store may be a plain non-atomic write.
///
/// # Safety
/// Caller guarantees `src` is readable for `len` bytes and `dst` is writable
/// for `len` bytes; the two ranges do not overlap.
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + WORD <= len {
        let word = (*src.add(off).cast::<AtomicU64>()).load(Ordering::Acquire);
        ptr::write_unaligned(dst.add(off).cast::<u64>(), word);
        off += WORD;
    }
    while off < len {
        let byte = (*src.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        ptr::write(dst.add(off), byte);
        off += 1;
    }
}

/// Copy `len` bytes from private/raw `src` into shared `dst` using only
/// atomic stores (release for the wide words, relaxed for the tail).
///
/// # Safety
/// Caller guarantees `src` is readable for `len` bytes and `dst` is writable
/// for `len` bytes; the two ranges do not overlap.
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let mut off = 0usize;
    while off + WORD <= len {
        let word = ptr::read_unaligned(src.add(off).cast::<u64>());
        (*dst.add(off).cast::<AtomicU64>()).store(word, Ordering::Release);
        off += WORD;
    }
    while off < len {
        let byte = ptr::read(src.add(off));
        (*dst.add(off).cast::<AtomicU8>()).store(byte, Ordering::Relaxed);
        off += 1;
    }
}

/// Zero `len` bytes at `dst` with atomic stores only.
///
/// # Safety
/// Caller guarantees `dst` is writable for `len` bytes.
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + WORD <= len {
        (*dst.add(off).cast::<AtomicU64>()).store(0, Ordering::Release);
        off += WORD;
    }
    while off < len {
        (*dst.add(off).cast::<AtomicU8>()).store(0, Ordering::Relaxed);
        off += 1;
    }
}

/// Compare two raw byte ranges with atomic loads on both sides. Returns true
/// when every byte matches.
///
/// # Safety
/// Caller guarantees `a` and `b` are each readable for `len` bytes.
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let mut off = 0usize;
    while off + WORD <= len {
        let va = (*a.add(off).cast::<AtomicU64>()).load(Ordering::Acquire);
        let vb = (*b.add(off).cast::<AtomicU64>()).load(Ordering::Acquire);
        if va != vb {
            return false;
        }
        off += WORD;
    }
    while off < len {
        let va = (*a.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        let vb = (*b.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        if va != vb {
            return false;
        }
        off += 1;
    }
    true
}

/// Round `n` up to the next multiple of `align`. Returns `None` on overflow
/// or when `align` is zero. `align == 1` always succeeds.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 {
        return None;
    }
    let mask = align.checked_sub(1)?;
    // Power-of-two alignments take the cheap branch; everything else falls
    // back to checked remainder arithmetic without panicking division.
    if align & mask == 0 {
        n.checked_add(mask).map(|v| v & !mask)
    } else {
        let rem = n % align;
        if rem == 0 {
            Some(n)
        } else {
            n.checked_add(align - rem)
        }
    }
}

/// Compute `base + count * stride + extra` with every step overflow-checked.
/// Returns `None` if any multiplication or addition overflows `usize`.
pub fn checked_mul_add(
    base: usize,
    count: usize,
    stride: usize,
    extra: usize,
) -> Option<usize> {
    let scaled = count.checked_mul(stride)?;
    let shifted = base.checked_add(scaled)?;
    shifted.checked_add(extra)
}
