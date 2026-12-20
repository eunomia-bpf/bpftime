//! Atomic SHM copies preserve word-sized updates without forming byte slices.
use core::sync::atomic::{AtomicI32, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_add(align.checked_sub(1)?).map(|v| v & !(align - 1))
}
// Match load/store widths and alignment. Local endpoints may be unaligned;
// a null store source means zero fill. All shared endpoints use atomics.
macro_rules! chunks {
    ($op:ident, $shared:ident, $local:ident, $len:ident, $i:ident) => {
        $op!($shared, $local, $len, $i, u64, AtomicU64, 8, while);
        $op!($shared, $local, $len, $i, u32, AtomicU32, 4, if);
        $op!($shared, $local, $len, $i, u16, AtomicU16, 2, if);
        $op!($shared, $local, $len, $i, u8, AtomicU8, 1, while);
    };
}
macro_rules! load {
    ($src:ident, $dst:ident, $len:ident, $i:ident, $t:ty, $a:ty, $n:expr, $loop:tt) => {
        $loop $len - $i >= $n && ($src.add($i) as usize) % $n == 0 {
            let value = (&*$src.add($i).cast::<$a>()).load(Ordering::Relaxed);
            $dst.add($i).cast::<$t>().write_unaligned(value);
            $i += $n;
        }
    };
}
macro_rules! store {
    ($dst:ident, $src:ident, $len:ident, $i:ident, $t:ty, $a:ty, $n:expr, $loop:tt) => {
        $loop $len - $i >= $n && ($dst.add($i) as usize) % $n == 0 {
            let value = if $src.is_null() { 0 } else { $src.add($i).cast::<$t>().read_unaligned() };
            (&*$dst.add($i).cast::<$a>()).store(value, Ordering::Relaxed);
            $i += $n;
        }
    };
}
#[inline]
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    chunks!(load, src, dst, len, i);
}
#[inline]
pub unsafe fn atomic_store_bytes(dst: *mut u8, src: *const u8, len: usize) {
    let mut i = 0;
    chunks!(store, dst, src, len, i);
}
pub unsafe fn atomic_zero_bytes(dst: *mut u8, len: usize) {
    atomic_store_bytes(dst, core::ptr::null(), len);
}
// Use the same chunk widths as stores: overlapping atomic accesses of
// different sizes during slot reuse are undefined in Rust.
macro_rules! compare {
    ($src:ident, $other:ident, $len:ident, $i:ident, $t:ty, $a:ty, $n:expr, $loop:tt) => {
        $loop $len - $i >= $n && ($src.add($i) as usize) % $n == 0 {
            let value = (&*$src.add($i).cast::<$a>()).load(Ordering::Relaxed);
            if value != $other.add($i).cast::<$t>().read_unaligned() {
                return false;
            }
            $i += $n;
        }
    };
}
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let mut i = 0;
    chunks!(compare, a, b, len, i);
    true
}

/// A fixed-stride sequence of initialized objects in a mapped extent.
pub(crate) struct ShmStrided<'a, T> {
    base: *const u8, count: usize, stride: usize,
    borrow: core::marker::PhantomData<&'a T>,
}
impl<'a, T> ShmStrided<'a, T> {
    /// # Safety
    /// Same requirements as `new`; geometry was already validated at map initialization.
    #[inline(always)]
    pub(crate) unsafe fn from_validated(base: *const u8, count: usize, stride: usize) -> Self {
        Self { base, count, stride, borrow: core::marker::PhantomData }
    }

    #[inline(always)]
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        if index >= self.count { return None; }
        // SAFETY: construction validated the stride and every object.
        Some(unsafe { &*self.base.add(index * self.stride).cast::<T>() })
    }
}

/// Fixed-width atomic storage; construction checks geometry once.
/// The lifetime covers only this call's borrow of the mapped storage.
pub(crate) struct ShmWords<'a, T> { words: &'a [T] }
impl<'a, T> ShmWords<'a, T> {
    /// # Safety
    /// Same requirements as `new`; geometry was already validated at map initialization.
    #[inline(always)]
    pub(crate) unsafe fn from_validated(base: *mut T, len: usize) -> Self {
        Self { words: core::slice::from_raw_parts(base, len) }
    }

    /// # Safety
    /// Every element must be initialized and valid for shared access for `'a`.
    /// All concurrent accesses must use the same atomic width.
    #[inline(always)]
    pub(crate) unsafe fn new(base: *mut T, len: usize) -> Option<Self> {
        if base.is_null() || (base as usize) % core::mem::align_of::<T>() != 0
            || len > isize::MAX as usize / core::mem::size_of::<T>() { return None; }
        Some(Self { words: core::slice::from_raw_parts(base, len) })
    }
    #[inline(always)]
    pub(crate) fn get(&self, index: usize) -> Option<&T> { self.words.get(index) }
    #[inline(always)]
    pub(crate) fn ptr(&self, index: usize) -> *mut T {
        if index <= self.words.len() { self.words.as_ptr().wrapping_add(index) as *mut T }
        else { core::ptr::null_mut() }
    }
}

/// A mapped extent. Never borrows shared storage as a byte slice.
pub(crate) struct ShmView { base: *mut u8, len: usize }
macro_rules! atomic_view {
    ($name:ident, $ty:ty) => {
        #[inline(always)]
        pub(crate) fn $name(&self, off: usize) -> Option<&$ty> {
            let p = self.ptr(off, core::mem::size_of::<$ty>())?;
            if (p as usize) % core::mem::align_of::<$ty>() != 0 { return None; }
            // SAFETY: construction establishes the extent; ptr checked its bounds.
            Some(unsafe { &*p.cast::<$ty>() })
        }
    };
}
impl ShmView {
    #[inline(always)]
    pub(crate) fn subview(&self, off: usize, len: usize) -> Option<Self> {
        Some(Self { base: self.ptr(off, len)?, len })
    }

    /// # Safety
    /// The extent must be valid for pointer arithmetic, mapped and initialized
    /// for every use of this view.
    /// Callers synchronize access and never concurrently mix atomic widths or
    /// atomic and non-atomic access to overlapping storage.
    #[inline(always)]
    pub(crate) unsafe fn new(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() { return None; }
        Some(Self { base, len })
    }
    #[inline(always)]
    pub(crate) fn ptr(&self, off: usize, size: usize) -> Option<*mut u8> {
        if off.checked_add(size)? > self.len { return None; }
        Some(self.base.wrapping_add(off))
    }
    atomic_view!(atomic_u8, AtomicU8);
    atomic_view!(atomic_i32, AtomicI32);
    #[inline(always)]
    pub(crate) fn read_bytes(&self, off: usize, dst: &mut [u8]) -> bool {
        let Some(p) = self.ptr(off, dst.len()) else { return false; };
        unsafe { atomic_load_bytes(p, dst.as_mut_ptr(), dst.len()); }
        true
    }
    #[inline(always)]
    pub(crate) fn eq_bytes(&self, other: &[u8]) -> bool {
        self.ptr(0, other.len()).is_some_and(|p| unsafe { atomic_cmp_bytes(p, other.as_ptr(), other.len()) })
    }
    pub(crate) fn zero_bytes(&self) { unsafe { atomic_zero_bytes(self.base, self.len); } }
    // LPM's published layout uses 64/32/8-bit chunks, including byte tails.
    #[inline(always)]
    pub(crate) fn write_stride_bytes(&self, off: usize, src: &[u8]) -> bool {
        let Some(dst) = self.ptr(off, src.len()) else { return false; };
        let (src, len, mut i) = (src.as_ptr(), src.len(), 0);
        unsafe {
            store!(dst, src, len, i, u64, AtomicU64, 8, while);
            store!(dst, src, len, i, u32, AtomicU32, 4, if);
            store!(dst, src, len, i, u8, AtomicU8, 1, while);
        }
        true
    }
    #[inline(always)]
    pub(crate) fn write_bytes(&self, off: usize, src: &[u8]) -> bool {
        let Some(p) = self.ptr(off, src.len()) else { return false; };
        unsafe { atomic_store_bytes(p, src.as_ptr(), src.len()); }
        true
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
