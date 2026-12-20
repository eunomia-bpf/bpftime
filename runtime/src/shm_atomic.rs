//! Atomic SHM copies preserve word-sized updates without forming byte slices.
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_add(align.checked_sub(1)?).map(|v| v & !(align - 1))
}
#[inline]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    &*p.cast()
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
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    (0..len).all(|i| {
        (&*a.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed)
            == (&*b.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed)
    })
}
