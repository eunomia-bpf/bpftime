//! Raw storage views and transfers. Shared updates preserve atomic widths.
use core::sync::atomic::{Ordering::*, *};

pub fn fail(err: &mut i32, code: i64) -> *mut u8 {
    *err = code as i32;
    Default::default()
}
/// The caller establishes the live extent once. Preserve the same atomic
/// widths for reads, writes and comparisons, including unaligned tails.
#[derive(Clone, Copy, Default)]
pub(crate) struct ShmSlice<'a>(pub &'a [AtomicU8]);
impl<'a> ShmSlice<'a> {
    #[inline(always)]
    pub unsafe fn new(ptr: *const u8, len: usize) -> Self {
        Self(unsafe { core::slice::from_raw_parts(ptr.cast(), len) })
    }
    #[inline(always)]
    pub fn from_mut(buf: &'a mut [u8]) -> Self {
        Self(AtomicU8::from_mut_slice(buf))
    }
    #[inline(always)]
    pub fn ptr(self) -> *mut u8 {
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
        store_bytes(self.0, Some(src));
    }
    pub fn copy(self, src: Input) {
        for (dst, word) in self.0.chunks(8).zip(src.blocks::<8>()) {
            Self(dst).store(&word);
        }
    }
    pub fn clear(self) {
        store_bytes(self.0, None);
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
    pub unsafe fn new(ptr: *const u8, len: usize) -> Self {
        if super::shm::contains(ptr as u64, len as u64) {
            unsafe { ShmSlice::new(ptr, len) }.input()
        } else {
            Self::Local(unsafe { core::slice::from_raw_parts(ptr, len) })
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
        let end = some_or_return!(off.checked_add(dst.len()).filter(|&e| e <= self.len()));
        match self {
            Self::Local(slice) => dst.copy_from_slice(some_or_return!(slice.get(off..end))),
            Self::Shared(slice) => load_bytes(some_or_return!(slice.get(off..end)), dst),
        }
    }
    #[inline(always)]
    pub fn word(self) -> [u8; 8] {
        // Preserve one load for aligned short keys, including the IPv4 trie.
        let mut out = [0u8; 8];
        self.read(0, &mut out[..self.len().min(8)]);
        out
    }
    pub fn blocks<const N: usize>(self) -> impl ExactSizeIterator<Item = [u8; N]> + Clone + 'a {
        (0..self.len()).step_by(N).map(move |off| {
            let mut word = [0; N];
            if let Some(dst) = word.get_mut(..self.len().saturating_sub(off).min(N)) {
                self.read(off, dst);
            }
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
    ($loop:tt, $n:literal, $atomic:ident, $ty:ty, $idx:ident, $shared:ident, $len:ident,
     |$word:ident, $bytes:ident, $int:ident| $body:block) => {
        $loop $len - $idx >= $n && ($shared.as_ptr().addr() + $idx).is_multiple_of($n) {
            let $word = unsafe { &*$shared.as_ptr().add($idx).cast::<$atomic>() };
            type $bytes = [u8; $n];
            type $int = $ty;
            $body
            $idx += $n;
        }
    };
}
macro_rules! for_chunks {
    ($idx:ident, $($op:tt)*) => {
        let mut $idx = 0;
        chunk!(while, 8, AtomicU64, u64, $idx, $($op)*);
        chunk!(if, 4, AtomicU32, u32, $idx, $($op)*);
        chunk!(if, 2, AtomicU16, u16, $idx, $($op)*);
        chunk!(while, 1, AtomicU8, u8, $idx, $($op)*);
    };
}
#[inline(always)]
fn load_bytes(src: &[AtomicU8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    for_chunks!(idx, src, len, |word, Bytes, _Int| {
        if let Some(out) = dst.get_mut(idx..idx + size_of::<Bytes>()) {
            out.copy_from_slice(&word.load(Relaxed).to_ne_bytes());
        }
    });
}
#[inline(always)]
pub fn store_bytes(dst: &[AtomicU8], src: Option<&[u8]>) {
    let len = src.map_or(dst.len(), |buf| dst.len().min(buf.len()));
    for_chunks!(idx, dst, len, |word, Bytes, Int| {
        let val = src.and_then(|buf| buf.get(idx..idx + size_of::<Bytes>())?.try_into().ok());
        word.store(val.map_or(0, Int::from_ne_bytes), Relaxed);
    });
}
#[cfg(test)]
#[inline(always)]
pub unsafe fn atomic_load_bytes(src: *const u8, dst: *mut u8, len: usize) {
    return_if!(len == 0);
    let shared = unsafe { ShmSlice::new(src, len).0 };
    load_bytes(shared, unsafe { core::slice::from_raw_parts_mut(dst, len) });
}
// Compare big-endian prefix bits. Writers must use the same atomic widths.
#[inline(always)]
pub fn atomic_prefix(node: &[AtomicU8], key: &[u8], bits: u32) -> usize {
    let limit = bits as usize;
    let lhs = Input::Shared(node).blocks::<8>();
    let pairs = lhs.zip(Input::Local(key).blocks());
    for (idx, (lhs, rhs)) in pairs.take(limit.div_ceil(64)).enumerate() {
        let diff = u64::from_be_bytes(lhs) ^ u64::from_be_bytes(rhs);
        if diff != 0 {
            return limit.min(idx * 64 + diff.leading_zeros() as usize);
        }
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
                let dst = shared.as_mut_ptr().cast::<u8>().wrapping_add(offset);
                let src = &mut local[1..1 + len];
                let data = unsafe { super::ShmSlice::new(dst, len) };
                data.store(src);
                let same = |s: &[u8]| {
                    let other = unsafe { super::ShmSlice::new(s.as_ptr(), s.len()) };
                    data.input().blocks::<8>().eq(other.input().blocks())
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
