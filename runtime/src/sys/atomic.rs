//! Raw storage views and transfers. Shared updates preserve atomic widths.
use crate::map::{Data, Key};
use core::ptr;
use core::sync::atomic::{Ordering::*, *};

pub fn fail(err: &mut i32, code: i64) -> Data {
    *err = code as i32;
    ptr::null_mut()
}
/// A null four-byte key restarts iteration at the first entry.
#[inline(always)]
pub unsafe fn read_key(key: Key) -> u32 {
    return_if!(key.is_null(), u32::MAX);
    unsafe { key.cast::<u32>().read_unaligned() }
}
/// The caller establishes the live extent once. Preserve the same atomic
/// widths for reads, writes and comparisons, including unaligned tails.
#[derive(Clone, Copy, Default)]
pub(crate) struct ShmSlice<'a>(pub &'a [AtomicU8]);
impl<'a> ShmSlice<'a> {
    #[inline(always)]
    pub unsafe fn new(p: Key, len: usize) -> Self {
        Self(unsafe { core::slice::from_raw_parts(p.cast(), len) })
    }
    #[inline(always)]
    pub fn ptr(self) -> Data {
        self.0.as_ptr().cast_mut().cast()
    }
    #[inline(always)]
    pub fn range(self, off: usize, len: usize) -> Self {
        Self(self.0.get(off..off.saturating_add(len)).unwrap_or_default())
    }
    pub fn input(self) -> Input<'a> {
        Input::Shared(self.0)
    }
    pub fn store(self, src: &[u8]) {
        unsafe { atomic_store_bytes(self.ptr(), src.as_ptr(), self.0.len().min(src.len())) }
    }
    pub fn copy(self, src: Input) {
        for (d, w) in self.0.chunks(8).zip(src.blocks::<8>()) {
            Self(d).store(&w);
        }
    }
    pub fn clear(self) {
        unsafe { atomic_store_bytes(self.ptr(), ptr::null(), self.0.len()) }
    }
}
// A caller's key may be unaligned or a live map value. Only shared storage
// allows an interior-mutable atomic borrow. Local input stays read-only.
#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    Local(&'a [u8]),
    Shared(&'a [AtomicU8]),
}
impl<'a> Input<'a> {
    #[inline(always)]
    pub unsafe fn new(p: Key, len: usize) -> Self {
        if crate::shm::segment::bounds(p as u64, len as u64) {
            unsafe { ShmSlice::new(p, len) }.input()
        } else {
            Self::Local(unsafe { core::slice::from_raw_parts(p, len) })
        }
    }
    pub fn len(self) -> usize {
        match self {
            Self::Local(s) => s.len(),
            Self::Shared(s) => s.len(),
        }
    }
    #[inline(always)]
    pub fn read(self, off: usize, dst: &mut [u8]) {
        return_if!(off.saturating_add(dst.len()) > self.len());
        match self {
            Self::Local(s) => dst.copy_from_slice(&s[off..off + dst.len()]),
            Self::Shared(s) => unsafe {
                atomic_load_bytes(s.as_ptr().add(off).cast(), dst.as_mut_ptr(), dst.len())
            },
        }
    }
    #[inline(always)]
    pub fn word(self) -> [u8; 8] {
        // Preserve one load for aligned short keys, including the IPv4 trie.
        match self {
            Self::Local(s) if s.len() == 4 => {
                (u32::from_le_bytes(s.try_into().unwrap_or_default()) as u64).to_le_bytes()
            }
            Self::Local(s) if s.len() == 8 => s.try_into().unwrap_or_default(),
            Self::Shared(s) if s.len() == 4 && s.as_ptr().cast::<u32>().is_aligned() => {
                let n = unsafe { AtomicU32::from_ptr(s.as_ptr().cast_mut().cast()) }.load(Relaxed);
                (n.to_le() as u64).to_le_bytes()
            }
            Self::Shared(s) if s.len() == 8 && s.as_ptr().cast::<u64>().is_aligned() => {
                let n = unsafe { AtomicU64::from_ptr(s.as_ptr().cast_mut().cast()) };
                n.load(Relaxed).to_ne_bytes()
            }
            _ => self.blocks().next().unwrap_or_default(),
        }
    }
    pub fn blocks<const N: usize>(self) -> impl Iterator<Item = [u8; N]> + Clone + 'a {
        (0..self.len()).step_by(N).map(move |off| {
            let mut word = [0; N];
            self.read(off, &mut word[..N.min(self.len() - off)]);
            word
        })
    }
    // Snapshot a short key once for all probes. Wide inputs stream in bounded blocks.
    pub fn snapshot<const N: usize>(self) -> impl Iterator<Item = [u8; N]> + Clone + 'a {
        let mut blocks = self.blocks();
        let short = (self.len() <= N).then(|| blocks.next()).flatten();
        short.into_iter().chain(blocks)
    }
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
// Compare big-endian prefix bits. Writers must use the same atomic widths.
#[inline(always)]
pub fn atomic_prefix(node: &[AtomicU8], key: &[u8], bits: u32) -> usize {
    let limit = bits as usize;
    let pairs = Input::Shared(node)
        .blocks::<8>()
        .zip(Input::Local(key).blocks());
    for (i, (a, b)) in pairs.take(limit.div_ceil(64)).enumerate() {
        let diff = u64::from_be_bytes(a) ^ u64::from_be_bytes(b);
        return_if!(diff != 0, limit.min(i * 64 + diff.leading_zeros() as usize));
    }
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
                    let src = &mut local[1..1 + len];
                    let data = super::ShmSlice::new(dst, len);
                    data.store(src);
                    let same = |s: &[u8]| {
                        data.input()
                            .blocks::<8>()
                            .eq(super::Input::new(s.as_ptr(), len).blocks())
                    };
                    assert!(same(src));
                    for i in 0..len {
                        src[i] = 1;
                        assert!(!same(src));
                        src[i] = 0;
                    }
                }
            }
        }
    }
}
