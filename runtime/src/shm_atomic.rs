/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 *
 * Shared-memory raw-pointer atomics. These helpers never build a Rust
 * reference (`&[u8]` / `&mut [u8]`) over cross-process shared memory: every
 * access goes through `AtomicU64` / `AtomicU8` on a raw pointer, so the
 * aliasing rules of references cannot be violated by another process mapping
 * the same segment.
 */
use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Copy `len` bytes from shared-memory `src` into local `dst` using relaxed
/// acquire atomic loads (8-byte chunks, then a byte tail).
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` must be writable for
/// `len` bytes; the two ranges must not overlap.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_atomic_load_bytes(
    src: *const u8,
    dst: *mut u8,
    len: usize,
) {
    if src.is_null() || dst.is_null() {
        return;
    }
    let mut off = 0usize;
    while len - off >= core::mem::size_of::<u64>() {
        let word = (src.add(off) as *const AtomicU64)
            .read_volatile()
            .load(Ordering::Acquire);
        (dst.add(off) as *mut u64).write_volatile(word);
        off += core::mem::size_of::<u64>();
    }
    while off < len {
        let byte = (src.add(off) as *const AtomicU8)
            .read_volatile()
            .load(Ordering::Acquire);
        dst.add(off).write_volatile(byte);
        off += 1;
    }
}

/// Copy `len` bytes from local `src` into shared-memory `dst` using release
/// atomic stores (8-byte chunks, then a byte tail).
///
/// # Safety
/// `src` must be readable for `len` bytes and `dst` must be writable for
/// `len` bytes; the two ranges must not overlap.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_atomic_store_bytes(
    dst: *mut u8,
    src: *const u8,
    len: usize,
) {
    if src.is_null() || dst.is_null() {
        return;
    }
    let mut off = 0usize;
    while len - off >= core::mem::size_of::<u64>() {
        let mut raw = [0u8; core::mem::size_of::<u64>()];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = src.add(off + i).read_volatile();
        }
        let word = u64::from_ne_bytes(raw);
        (dst.add(off) as *mut AtomicU64)
            .read_volatile()
            .store(word, Ordering::Release);
        off += core::mem::size_of::<u64>();
    }
    while off < len {
        (dst.add(off) as *mut AtomicU8)
            .read_volatile()
            .store(src.add(off).read_volatile(), Ordering::Release);
        off += 1;
    }
}

/// Zero `len` bytes of shared memory with release atomic stores.
///
/// # Safety
/// `dst` must be writable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_atomic_zero_bytes(dst: *mut u8, len: usize) {
    if dst.is_null() {
        return;
    }
    let mut off = 0usize;
    while len - off >= core::mem::size_of::<u64>() {
        (dst.add(off) as *mut AtomicU64)
            .read_volatile()
            .store(0, Ordering::Release);
        off += core::mem::size_of::<u64>();
    }
    while off < len {
        (dst.add(off) as *mut AtomicU8)
            .read_volatile()
            .store(0, Ordering::Release);
        off += 1;
    }
}

/// Compare `len` bytes of two shared-memory regions with acquire atomic loads.
/// Returns `true` when every byte matches (or `len == 0`).
///
/// # Safety
/// `a` and `b` must each be readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_atomic_cmp_bytes(
    a: *const u8,
    b: *const u8,
    len: usize,
) -> bool {
    if a.is_null() || b.is_null() {
        return a == b;
    }
    for off in 0..len {
        let left = (a.add(off) as *const AtomicU8)
            .read_volatile()
            .load(Ordering::Acquire);
        let right = (b.add(off) as *const AtomicU8)
            .read_volatile()
            .load(Ordering::Acquire);
        if left != right {
            return false;
        }
    }
    true
}

/// Checked `align_up`: round `n` up to `align`. Returns `None` on a zero /
/// non-power-of-two alignment or on overflow, never panics.
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    let mask = align - 1;
    n.checked_add(mask).map(|v| v & !mask)
}

/// C ABI wrapper: writes the rounded value into `out` and returns `true`;
/// returns `false` without touching `out` on a bad alignment or overflow.
///
/// # Safety
/// `out` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_align_up(
    n: usize,
    align: usize,
    out: *mut usize,
) -> bool {
    if out.is_null() {
        return false;
    }
    match align_up(n, align) {
        Some(v) => {
            out.write_volatile(v);
            true
        }
        None => false,
    }
}

/// Checked `base + count * elem_size` for shared-memory offset math.
/// Returns `None` on overflow, never panics.
pub fn checked_mul_add(base: usize, count: usize, elem_size: usize) -> Option<usize> {
    count
        .checked_mul(elem_size)
        .and_then(|scaled| base.checked_add(scaled))
}

/// C ABI wrapper for [`checked_mul_add`].
///
/// # Safety
/// `out` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_checked_mul_add(
    base: usize,
    count: usize,
    elem_size: usize,
    out: *mut usize,
) -> bool {
    if out.is_null() {
        return false;
    }
    match checked_mul_add(base, count, elem_size) {
        Some(v) => {
            out.write_volatile(v);
            true
        }
        None => false,
    }
}
