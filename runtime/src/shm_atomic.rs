/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Raw-pointer atomic helpers for cross-process shared memory.
//!
//! Shared memory is never wrapped in `&[u8]` / `&mut [u8]`: every access goes
//! through `core::sync::atomic` types over raw pointers, so torn single-byte
//! and single-u64 stores are impossible even when another process maps the
//! same segment at a different address.

use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Copy `len` bytes from shared-memory `src` into local `dst` using relaxed
/// atomic loads (acquire on the head/tail boundary words).
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let word = (*src.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed);
        dst.add(off).cast::<u64>().write_unaligned(word);
        off += 8;
    }
    while off < len {
        let byte = (*src.add(off).cast::<AtomicU8>()).load(Ordering::Acquire);
        dst.add(off).write(byte);
        off += 1;
    }
}

/// Copy `len` bytes from local `src` into shared-memory `dst` using relaxed
/// atomic stores (release on the head/tail boundary bytes).
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        let word = src.add(off).cast::<u64>().read_unaligned();
        (*dst.add(off).cast::<AtomicU64>()).store(word, Ordering::Relaxed);
        off += 8;
    }
    while off < len {
        let byte = src.add(off).read();
        (*dst.add(off).cast::<AtomicU8>()).store(byte, Ordering::Release);
        off += 1;
    }
}

/// Zero `len` bytes of shared memory with relaxed/release atomic stores.
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    let mut off = 0usize;
    while off + 8 <= len {
        (*dst.add(off).cast::<AtomicU64>()).store(0, Ordering::Relaxed);
        off += 8;
    }
    while off < len {
        (*dst.add(off).cast::<AtomicU8>()).store(0, Ordering::Release);
        off += 1;
    }
}

/// Compare two shared-memory regions byte by byte with relaxed atomic loads.
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    for off in 0..len {
        let x = (*a.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        let y = (*b.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        if x != y {
            return false;
        }
    }
    true
}

/// Round `n` up to `align`, which must be a power of two. Returns `None` on
/// overflow or a non-power-of-two alignment instead of panicking.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    n.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// Compute `a * b + c` with checked arithmetic; `None` means the result does
/// not fit in `usize` (shared-memory size calculations feed this directly).
pub fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}
