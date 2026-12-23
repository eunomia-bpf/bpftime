//! Raw storage views and transfers. Shared updates preserve atomic widths.
use crate::map::{Data, Key};
use core::ptr;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::*};

/// Record the negative code when the caller requested one, then return null.
#[inline(always)]
pub fn fail(err_out: &mut i32, code: i64) -> Data {
    *err_out = code as i32;
    ptr::null_mut()
}

/// Read a four-byte key; a null key yields u32::MAX to restart iteration.
#[inline(always)]
pub unsafe fn read_key(key: Key) -> u32 {
    return_if!(key.is_null(), u32::MAX);
    unsafe { key.cast::<u32>().read_unaligned() }
}

/// Check a typed range before doing pointer arithmetic. The caller still
/// owns initialization, publication and the lifetime of any resulting borrow.
#[inline]
pub(crate) fn span<T>(base: Data, bytes: usize, off: usize, len: usize) -> Option<*mut T> {
    return_if!(len < size_of::<T>() || len > bytes.checked_sub(off)?, None);
    let p = base.wrapping_add(off).cast::<T>();
    (!base.is_null() && p.is_aligned()).then_some(p)
}

/// Keep the allocation pointer and remaining byte count alongside the header borrow.
pub(crate) struct View<'a, T>(&'a T, Data, usize);
impl<'a, T> View<'a, T> {
    /// Keep the published session and initialized object live for `'a`.
    pub(crate) unsafe fn new(base: Data) -> Option<Self> {
        let (start, len) = super::shm::state_mapping()?;
        unsafe { Self::from_region(start, len, base.addr().checked_sub(start.addr())?) }
    }
    /// # Safety
    /// A non-null base must map `bytes` bytes for `'a`. If the header
    /// fits at `off`, it must be initialized and shareable for that lifetime.
    pub(super) unsafe fn from_region(base: Data, bytes: usize, off: usize) -> Option<Self> {
        return_if!(bytes > isize::MAX as usize, None);
        let header = span::<T>(base, bytes, off, size_of::<T>())?;
        Some(Self(unsafe { &*header }, header.cast(), bytes - off))
    }
    /// # Safety
    /// An in-bounds range must contain initialized `U`s shared for `'a`.
    /// The view checks alignment and the entire trailing range before borrowing.
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> Option<&'a [U]> {
        let bytes = len.checked_mul(size_of::<U>())?;
        return_if!(
            offset < size_of::<T>() || bytes > self.2.checked_sub(offset)?,
            None
        );
        let p = self.offset(offset).cast::<U>();
        p.is_aligned()
            .then(|| unsafe { core::slice::from_raw_parts(p, len) })
    }
    pub(crate) fn offset(&self, bytes: usize) -> Data {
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
    pub unsafe fn write(&self, base: Data, pos: u64, src: Key, len: usize) {
        let (off, first) = self.span(pos);
        unsafe {
            ptr::copy_nonoverlapping(src, base.add(off), len.min(first));
            if len > first {
                ptr::copy_nonoverlapping(src.add(first), base, len - first);
            }
        }
    }
}
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    Some(n.checked_add(mask)? & !mask)
}
#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    unsafe { AtomicU64::from_ptr(p.cast_mut()) }
}
impl crate::BloomFilter {
    /// The mask covers the mapped bit array. The input spans value_size live bytes.
    pub(crate) unsafe fn apply(&self, value: Key, flags: Option<u64>) -> i64 {
        use super::EINVAL;
        use crate::map::bloom_filter::CHUNK;
        return_if!(flags.is_some_and(|f| f != 0), -EINVAL);
        return_if!(self.bits.is_null() || value.is_null(), -EINVAL);
        return_if!(self.value_size == 0 || self.nr_hashes == 0, -EINVAL);
        let bits = unsafe {
            core::slice::from_raw_parts(self.bits.cast(), (self.bit_mask >> 3) as usize + 1)
        };
        // Snapshot short inputs once for all seeds. Stream longer values
        // through the same fixed-size buffer, zero-padding only the tail.
        let len = self.value_size as usize;
        let read = |off: usize| {
            let mut chunk = [0u8; CHUNK];
            let n = (len - off).min(chunk.len());
            unsafe { atomic_load_bytes(value.add(off), chunk.as_mut_ptr(), n) };
            chunk
        };
        return_if!(
            len <= CHUNK,
            self.probe(bits, core::iter::once(read(0)), flags.is_some())
        );
        self.probe(bits, (0..len).step_by(CHUNK).map(read), flags.is_some())
    }
}
macro_rules! accessors {
    ($load:ident, $store:ident, $ty:ty, $atomic:ident) => {
        #[inline(always)]
        pub unsafe fn $load(p: *const $ty) -> $ty {
            unsafe { $atomic::from_ptr(p.cast_mut()) }.load(Acquire)
        }
        #[inline(always)]
        pub unsafe fn $store(p: *mut $ty, v: $ty) {
            unsafe { $atomic::from_ptr(p) }.store(v, Release)
        }
    };
}
accessors!(load32, store32, u32, AtomicU32);
accessors!(load64, store64, u64, AtomicU64);
#[inline(always)]
pub unsafe fn store_i32(slot: *mut i32, value: i32) {
    return_if!(slot.is_null());
    unsafe { store32(slot.cast(), value as u32) };
}

// Slot reuse requires matching atomic widths, even for comparisons. Local
// pointers can be unaligned and a null store source means zero fill.
macro_rules! chunk {
    ($loop:tt, $n:literal, $atomic:ident, $ty:ty, $i:ident, $shared:ident, $local:ident,
     $len:ident, |$word:ident, $ptr:ident| $body:block) => {
        $loop $len - $i >= $n && ($shared.wrapping_add($i) as usize).is_multiple_of($n) {
            let $word = unsafe { &*$shared.add($i).cast::<$atomic>() };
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
pub unsafe fn atomic_load_bytes(src: Key, dst: Data, len: usize) {
    chunks!(i, src, dst, len, |word, out| {
        unsafe { out.write_unaligned(word.load(Relaxed)) };
    });
}
#[inline(always)]
pub unsafe fn atomic_store_bytes(dst: Data, src: Key, len: usize) {
    let zero = src.is_null();
    chunks!(i, dst, src, len, |word, input| {
        let value = if zero {
            0
        } else {
            unsafe { input.read_unaligned() }
        };
        word.store(value, Relaxed);
    });
}
pub unsafe fn atomic_zero_bytes(dst: Data, len: usize) {
    unsafe { atomic_store_bytes(dst, core::ptr::null(), len) };
}
#[inline(always)]
pub unsafe fn atomic_cmp_bytes(a: Key, key: &[u8]) -> bool {
    let (b, len) = (key.as_ptr(), key.len());
    chunks!(i, a, b, len, |word, other| {
        let value = word.load(Relaxed);
        return_if!(value != unsafe { other.read_unaligned() }, false);
    });
    true
}

// Compare big-endian prefix bits. Writers must use the same atomic widths.
#[inline(always)]
pub unsafe fn atomic_prefix(node: &[AtomicU8], key: &[u8], bits: u32) -> usize {
    let limit = bits as usize;
    let compare = |len: usize| {
        let (node, key) = (node.as_ptr(), key.as_ptr());
        chunks!(i, node, key, len, |word, other| {
            return_if!(i * 8 >= limit, limit);
            let diff = (word.load(Relaxed) ^ unsafe { other.read_unaligned() }).to_be();
            return_if!(diff != 0, limit.min(i * 8 + diff.leading_zeros() as usize));
        });
        limit
    };
    match key.len().min(node.len()) {
        4 => compare(4),
        n => compare(n),
    }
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
                    let src = &mut local[1..1 + len];
                    super::atomic_store_bytes(dst, src.as_ptr(), len);
                    assert!(super::atomic_cmp_bytes(dst, src));
                    for i in 0..len {
                        src[i] = 1;
                        assert!(!super::atomic_cmp_bytes(dst, src));
                        src[i] = 0;
                    }
                }
            }
        }
    }
}
