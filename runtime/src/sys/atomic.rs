//! Atomic SHM copies preserve word-sized updates without forming byte slices.
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

/// The owner supplies capacity initialized occupancy words, accessed only
/// atomically after setup. A missing table behaves like an empty one.
#[inline(always)]
pub unsafe fn slots<'a>(table: *const u32, capacity: u32) -> &'a [AtomicU32] {
    if table.is_null()
        || capacity > i32::MAX as u32
        || capacity as usize > isize::MAX as usize / size_of::<u32>()
        || (table as usize)
            .checked_add(capacity as usize * size_of::<u32>())
            .is_none()
    {
        &[]
    } else {
        core::slice::from_raw_parts(table.cast(), capacity as usize)
    }
}

#[forbid(unsafe_code)]
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_add(align.checked_sub(1)?)
        .map(|v| v & !(align - 1))
}
#[inline(always)]
pub unsafe fn atom8<'a>(p: *const u8) -> &'a AtomicU8 {
    &*p.cast()
}

#[inline(always)]
pub(crate) unsafe fn atom64<'a>(p: *const u64) -> &'a AtomicU64 {
    &*p.cast()
}

#[inline(always)]
pub(crate) unsafe fn load64(p: *const u64) -> u64 {
    atom64(p).load(Ordering::Acquire)
}
#[inline(always)]
pub(crate) unsafe fn store64(p: *mut u64, v: u64) {
    atom64(p).store(v, Ordering::Release)
}

#[inline(always)]
pub unsafe fn load32(p: *const u32) -> u32 {
    (*p.cast::<AtomicU32>()).load(Ordering::Acquire)
}
#[inline(always)]
pub unsafe fn store32(p: *mut u32, v: u32) {
    (*p.cast::<AtomicU32>()).store(v, Ordering::Release)
}
#[inline(always)]
pub unsafe fn xchg32(p: *mut u32, v: u32) -> u32 {
    (*p.cast::<AtomicU32>()).swap(v, Ordering::AcqRel)
}

#[inline(always)]
pub unsafe fn store_i32(slot: *mut i32, value: i32) {
    if !slot.is_null() {
        store32(slot.cast(), value as u32);
    }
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
        $loop $len - $i >= $n && ($src.add($i) as usize).is_multiple_of($n) {
            let value = (&*$src.add($i).cast::<$a>()).load(Ordering::Relaxed);
            $dst.add($i).cast::<$t>().write_unaligned(value);
            $i += $n;
        }
    };
}
macro_rules! store {
    ($dst:ident, $src:ident, $len:ident, $i:ident, $t:ty, $a:ty, $n:expr, $loop:tt) => {
        $loop $len - $i >= $n && ($dst.add($i) as usize).is_multiple_of($n) {
            let value = if $src.is_null() { 0 } else { $src.add($i).cast::<$t>().read_unaligned() };
            (&*$dst.add($i).cast::<$a>()).store(value, Ordering::Relaxed);
            $i += $n;
        }
    };
}
#[inline(always)]
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    chunks!(load, src, dst, len, i);
}
#[inline(always)]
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
        $loop $len - $i >= $n && ($src.add($i) as usize).is_multiple_of($n) {
            let value = (&*$src.add($i).cast::<$a>()).load(Ordering::Relaxed);
            if value != $other.add($i).cast::<$t>().read_unaligned() {
                return false;
            }
            $i += $n;
        }
    };
}
#[inline(always)]
pub unsafe fn atomic_cmp_bytes(a: *const u8, b: *const u8, len: usize) -> bool {
    let mut i = 0;
    chunks!(compare, a, b, len, i);
    true
}

// Compare big-endian prefix bits with the same 8/4/2/1-byte widths as
// stores. The layout guarantees 8-byte alignment of the shared node.
#[inline(always)]
pub unsafe fn atomic_prefix(node: *const u8, key: *const u8, len: usize, limit: usize) -> usize {
    let mut off = 0;
    macro_rules! prefix {
        ($src:ident, $other:ident, $len:ident, $i:ident, $t:ty, $a:ty, $n:expr, $loop:tt) => {
            $loop $i * 8 < limit && $len - $i >= $n {
                let word = (*$src.add($i).cast::<$a>()).load(Ordering::Relaxed);
                let diff = (word ^ $other.add($i).cast::<$t>().read_unaligned()).to_be();
                if diff != 0 {
                    return limit.min($i * 8 + diff.leading_zeros() as usize);
                }
                $i += $n;
            }
        };
    }
    chunks!(prefix, node, key, len, off);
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
