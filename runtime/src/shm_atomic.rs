/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Raw-pointer atomic helpers for cross-process shared memory.
//!
//! Every routine operates on raw pointers only: no `&[u8]` / `&mut [u8]`
//! reference is ever built over memory another process maps, so the aliasing
//! rules of references cannot be violated by a concurrent writer or a remap.
//! All traffic goes through `core::sync::atomic` word/byte accesses, and all
//! arithmetic is explicitly checked so neither bounds-check nor overflow
//! panic machinery can reach the link-time `nm -u` gate.
//!
//! Wide accesses step through 64/32/16-bit strides while the address is
//! aligned for the width; the unaligned tail is finished byte-wise, matching
//! the word-wise access pattern of the C++ side so a lock-free reader never
//! mixes widths with a concurrent writer. Loads are acquire and stores
//! release: on x86 this codegens to plain moves, while weakly ordered
//! architectures keep publication ordering without per-call-site fences.

use core::ptr;
use core::sync::atomic::{
	AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};

/// Atomic reference over a raw SHM address. `Atomic::from_ptr` carries a
/// debug-only alignment UB check (`ub_checks`) that would retain panic
/// machinery in the dev profile; `transmute` is a pure bitcast with no such
/// instrumentation. Alignment is guaranteed by construction: callers only
/// reach the word/half-word helpers behind explicit alignment predicates,
/// and every unaligned tail goes through [`atom8`].
#[inline(always)]
pub(crate) unsafe fn atom8(p: *const u8) -> &'static AtomicU8 {
	core::mem::transmute::<*const u8, &'static AtomicU8>(p)
}

#[inline(always)]
pub(crate) unsafe fn atom16(p: *const u16) -> &'static AtomicU16 {
	core::mem::transmute::<*const u16, &'static AtomicU16>(p)
}

#[inline(always)]
pub(crate) unsafe fn atom32(p: *const u32) -> &'static AtomicU32 {
	core::mem::transmute::<*const u32, &'static AtomicU32>(p)
}

#[inline(always)]
pub(crate) unsafe fn atom64(p: *const u64) -> &'static AtomicU64 {
	core::mem::transmute::<*const u64, &'static AtomicU64>(p)
}

#[inline(always)]
pub(crate) unsafe fn atom_usize(p: *const usize) -> &'static AtomicUsize {
	core::mem::transmute::<*const usize, &'static AtomicUsize>(p)
}

/// Checked `align_up`: `None` on overflow or when `align` is not a power of
/// two (alignment zero is invalid). Plain comparisons only: no compiler
/// overflow builtins are linked into the staticlib.
#[inline]
pub fn align_up(n: usize, align: usize) -> Option<usize> {
	if align == 0 || (align & (align - 1)) != 0 {
		return None;
	}
	let mask = align - 1;
	if n > usize::MAX - mask {
		return None;
	}
	Some((n + mask) & !mask)
}

/// Checked `a * b + c`; `None` if any step overflows `usize`.
#[inline]
pub fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
	let product = if a == 0 {
		0
	} else {
		// The explicit `a != 0` guard dominates the divisor so no
		// division-by-zero panic path is codegened.
		if b > usize::MAX / a {
			return None;
		}
		a * b
	};
	if product > usize::MAX - c {
		return None;
	}
	Some(product + c)
}

/// Copy `len` bytes from SHM `src` into local `dst` with acquire atomic
/// loads. Full aligned words are read with a single access so a concurrent
/// writer can never expose a torn word to a lock-free reader.
///
/// # Safety
/// `src..src+len` must be readable and `dst..dst+len` writable.
#[inline]
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
	let mut i = 0usize;
	while i + 8 <= len && (src.wrapping_add(i) as usize) & 7 == 0 {
		let v = atom64(src.wrapping_add(i) as *const u64)
			.load(Ordering::Acquire);
		(dst.wrapping_add(i) as *mut u64).write_unaligned(v);
		i += 8;
	}
	if i + 4 <= len && (src.wrapping_add(i) as usize) & 3 == 0 {
		let v = atom32(src.wrapping_add(i) as *const u32)
			.load(Ordering::Acquire);
		(dst.wrapping_add(i) as *mut u32).write_unaligned(v);
		i += 4;
	}
	if i + 2 <= len && (src.wrapping_add(i) as usize) & 1 == 0 {
		let v = atom16(src.wrapping_add(i) as *const u16)
			.load(Ordering::Acquire);
		(dst.wrapping_add(i) as *mut u16).write_unaligned(v);
		i += 2;
	}
	while i < len {
		let v = atom8(src.wrapping_add(i)).load(Ordering::Acquire);
		dst.wrapping_add(i).write(v);
		i += 1;
	}
}

/// Copy `len` bytes from local `src` into SHM `dst` with release atomic
/// stores. A null `src` zeroes the destination. Word-aligned chunks use one
/// store each, pairing with [`atomic_load_bytes`].
///
/// # Safety
/// `dst..dst+len` must be writable and, when non-null, `src..src+len`
/// readable.
#[inline]
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
	let mut i = 0usize;
	while i + 8 <= len && (dst.wrapping_add(i) as usize) & 7 == 0 {
		let v = if src.is_null() {
			0u64
		} else {
			(src.wrapping_add(i) as *const u64).read_unaligned()
		};
		atom64(dst.wrapping_add(i) as *const u64)
			.store(v, Ordering::Release);
		i += 8;
	}
	if i + 4 <= len && (dst.wrapping_add(i) as usize) & 3 == 0 {
		let v = if src.is_null() {
			0u32
		} else {
			(src.wrapping_add(i) as *const u32).read_unaligned()
		};
		atom32(dst.wrapping_add(i) as *const u32)
			.store(v, Ordering::Release);
		i += 4;
	}
	if i + 2 <= len && (dst.wrapping_add(i) as usize) & 1 == 0 {
		let v = if src.is_null() {
			0u16
		} else {
			(src.wrapping_add(i) as *const u16).read_unaligned()
		};
		atom16(dst.wrapping_add(i) as *const u16)
			.store(v, Ordering::Release);
		i += 2;
	}
	while i < len {
		let v = if src.is_null() {
			0u8
		} else {
			src.wrapping_add(i).read()
		};
		atom8(dst.wrapping_add(i)).store(v, Ordering::Release);
		i += 1;
	}
}

/// Zero `len` bytes of SHM with release atomic stores.
///
/// # Safety
/// `dst..dst+len` must be writable.
#[inline]
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
	atomic_store_bytes(dst, ptr::null(), len);
}

/// Compare two SHM byte ranges with acquire atomic loads, returning true
/// when every byte matches.
///
/// # Safety
/// `a..a+len` and `b..b+len` must both be readable.
#[inline]
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
	let mut i = 0usize;
	while i < len {
		let va = atom8(a.wrapping_add(i)).load(Ordering::Acquire);
		let vb = atom8(b.wrapping_add(i)).load(Ordering::Acquire);
		if va != vb {
			return false;
		}
		i += 1;
	}
	true
}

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
	atom32(p).load(Ordering::Acquire)
}

/// Release-store a 32-bit word at `p`.
///
/// # Safety
/// `p` must be valid for a 4-byte atomic write.
#[inline]
pub unsafe fn store_u32_release(p: *mut u32, v: u32) {
	atom32(p).store(v, Ordering::Release)
}

/// Acquire/release exchange of a 32-bit word at `p`.
///
/// # Safety
/// `p` must be valid for a 4-byte atomic read-modify-write.
#[inline]
pub unsafe fn exchange_u32_acqrel(p: *mut u32, v: u32) -> u32 {
	atom32(p).swap(v, Ordering::AcqRel)
}

/// Acquire-load a 64-bit word at `p` (ring producer/consumer positions).
///
/// # Safety
/// `p` must be valid for an 8-byte atomic read.
#[inline]
pub unsafe fn load_u64_acquire(p: *const u64) -> u64 {
	atom64(p).load(Ordering::Acquire)
}

/// Release-store a 64-bit word at `p`.
///
/// # Safety
/// `p` must be valid for an 8-byte atomic write.
#[inline]
pub unsafe fn store_u64_release(p: *mut u64, v: u64) {
	atom64(p).store(v, Ordering::Release)
}
