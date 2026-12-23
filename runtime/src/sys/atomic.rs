//! Raw storage views and transfers. Shared updates preserve atomic widths.
use crate::map::{Data, Key};
use core::ptr;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::*};

/// Record the negative code when the caller requested one, then return null.
#[inline(always)]
pub unsafe fn fail(err_out: *mut i32, code: i64) -> Data {
    if !err_out.is_null() {
        err_out.write(code as i32);
    }
    ptr::null_mut()
}

/// Read a four-byte key; a null key yields u32::MAX to restart iteration.
#[inline(always)]
pub unsafe fn read_key(key: Key) -> u32 {
    return_if!(key.is_null(), u32::MAX);
    key.cast::<u32>().read_unaligned()
}

/// Retain the allocation pointer: a borrow of the header covers only the header.
pub(crate) struct View<'a, T>(&'a T, *mut u8);
impl<T> View<'_, T> {
    /// Requires a live aligned header and its trailing storage throughout the borrow.
    pub(crate) unsafe fn new(base: *mut u8) -> Option<Self> {
        Some(Self(base.cast::<T>().as_ref()?, base))
    }
    /// Requires len aligned, initialized elements valid for shared access here.
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> &[U] {
        core::slice::from_raw_parts(self.offset(offset).cast(), len)
    }
    pub(crate) fn offset(&self, bytes: usize) -> *mut u8 {
        self.1.wrapping_add(bytes)
    }
}
impl<T> core::ops::Deref for View<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0
    }
}
impl crate::shm::ring::Ring {
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[inline]
    pub unsafe fn write(&self, base: *mut u8, pos: u64, src: *const u8, len: usize) {
        let (off, first) = self.span(pos);
        ptr::copy_nonoverlapping(src, base.add(off), len.min(first));
        if len > first {
            ptr::copy_nonoverlapping(src.add(first), base, len - first);
        }
    }
}
#[forbid(unsafe_code)]
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_add(align.checked_sub(1)?)
        .map(|v| v & !(align - 1))
}
#[inline(always)]
pub unsafe fn atom8<'a>(p: *const u8) -> &'a AtomicU8 {
    AtomicU8::from_ptr(p.cast_mut())
}
#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    AtomicU64::from_ptr(p.cast_mut())
}
impl crate::ffi::BloomFilter {
    /// The mask covers the mapped bit array. The input spans value_size live bytes.
    pub(crate) unsafe fn apply(&self, value: *const u8, flags: Option<u64>) -> i64 {
        use super::EINVAL;
        use crate::map::bloom_filter::CHUNK;
        return_if!(flags.is_some_and(|f| f != 0), -EINVAL);
        return_if!(self.bits.is_null() || value.is_null(), -EINVAL);
        return_if!(self.value_size == 0 || self.nr_hashes == 0, -EINVAL);
        let bits = core::slice::from_raw_parts(self.bits.cast(), (self.bit_mask >> 3) as usize + 1);
        // Snapshot short inputs once for all seeds. Stream longer values
        // through the same fixed-size buffer, zero-padding only the tail.
        let len = self.value_size as usize;
        let read = |off: usize| {
            let mut chunk = [0u8; CHUNK];
            let n = (len - off).min(chunk.len());
            atomic_load_bytes(value.add(off), chunk.as_mut_ptr(), n);
            chunk
        };
        if len <= CHUNK {
            return self.probe(bits, core::iter::once(read(0)), flags.is_some());
        }
        let chunks = (0..len).step_by(CHUNK).map(read);
        self.probe(bits, chunks, flags.is_some())
    }
}
macro_rules! accessors {
    ($load:ident, $store:ident, $ty:ty, $atomic:ident) => {
        #[inline(always)]
        pub unsafe fn $load(p: *const $ty) -> $ty {
            $atomic::from_ptr(p.cast_mut()).load(Acquire)
        }
        #[inline(always)]
        pub unsafe fn $store(p: *mut $ty, v: $ty) {
            $atomic::from_ptr(p).store(v, Release)
        }
    };
}
accessors!(load32, store32, u32, AtomicU32);
accessors!(load64, store64, u64, AtomicU64);
#[inline(always)]
pub unsafe fn store_i32(slot: *mut i32, value: i32) {
    if !slot.is_null() {
        store32(slot.cast(), value as u32);
    }
}

// Slot reuse requires matching atomic widths, even for comparisons. Local
// pointers can be unaligned and a null store source means zero fill.
macro_rules! chunk {
    ($loop:tt, $n:literal, $atomic:ident, $ty:ty, $i:ident, $shared:ident, $local:ident,
     $len:ident, |$word:ident, $ptr:ident| $body:block) => {
        $loop $len - $i >= $n && ($shared.add($i) as usize).is_multiple_of($n) {
            let $word = &*$shared.add($i).cast::<$atomic>();
            let $ptr = $local.wrapping_add($i).cast::<$ty>();
            $body
            $i += $n;
        }
    };
}
macro_rules! chunks {
    ($i:ident, $($op:tt)*) => {
        let mut $i = 0;
        chunk!(while, 8, AtomicU64, u64, $i, $($op)*);
        chunk!(if, 4, AtomicU32, u32, $i, $($op)*);
        chunk!(if, 2, AtomicU16, u16, $i, $($op)*);
        chunk!(while, 1, AtomicU8, u8, $i, $($op)*);
    };
}
#[inline(always)]
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    chunks!(i, src, dst, len, |word, out| {
        out.write_unaligned(word.load(Relaxed));
    });
}
#[inline(always)]
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    chunks!(i, dst, src, len, |word, input| {
        let value = if src.is_null() {
            0
        } else {
            input.read_unaligned()
        };
        word.store(value, Relaxed);
    });
}
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    atomic_store_bytes(dst, core::ptr::null(), len);
}
#[inline(always)]
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    chunks!(i, a, b, len, |word, other| {
        return_if!(word.load(Relaxed) != other.read_unaligned(), false);
    });
    true
}

// Compare big-endian prefix bits up to the first differing bit.
#[inline(always)]
pub unsafe fn atomic_prefix(node: *const u8, key: *const u8, len: usize, limit: usize) -> usize {
    chunks!(i, node, key, len, |word, other| {
        return_if!(i * 8 >= limit, limit);
        let diff = (word.load(Relaxed) ^ other.read_unaligned()).to_be();
        return_if!(diff != 0, limit.min(i * 8 + diff.leading_zeros() as usize));
    });
    limit
}
#[cfg(test)]
mod tests {
    #[test]
    fn compare_matches_store_widths_and_checks_every_tail_byte() {
        let mut shared = [0u64; 4];
        let mut local = [0u8; 33];
        for offset in 0..8 {
            for len in 0..=24 {
                unsafe {
                    let dst = shared.as_mut_ptr().cast::<u8>().add(offset);
                    let src = local.as_mut_ptr().add(1);
                    super::atomic_store_bytes(dst, src, len);
                    assert!(super::atomic_cmp_bytes(dst, src, len));
                    for i in 0..len {
                        src.add(i).write(1);
                        assert!(!super::atomic_cmp_bytes(dst, src, len));
                        src.add(i).write(0);
                    }
                }
            }
        }
    }
}
