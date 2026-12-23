// Raw spans into shared storage or caller-provided (possibly unaligned) buffers.
pub(crate) type Data = *mut u8;
pub(crate) type Key = *const u8;
pub(crate) mod array;
pub(crate) mod bloom_filter;
pub(crate) mod dispatch;
pub(crate) mod hash;
pub(crate) mod lpm_trie;
pub(crate) mod perf;
pub(crate) mod queue;
pub(crate) mod ringbuf;
pub(crate) mod stack_trace;

#[cfg(all(test, target_os = "linux"))]
#[path = "../tests/maps.rs"]
mod tests;

// Either end can be a live map value. The existing byte helpers treat their
// other operand as private, so transfer one word at a time through the stack.
#[inline]
unsafe fn copy_bytes(dst: Data, src: Key, len: usize) {
    let mut word = [0u8; 8];
    let mut off = 0;
    while off < len {
        let n = (len - off).min(8);
        crate::sys::atomic_load_bytes(src.add(off), word.as_mut_ptr(), n);
        crate::sys::atomic_store_bytes(dst.add(off), word.as_ptr(), n);
        off += n;
    }
}
