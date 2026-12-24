// Raw spans into shared storage or caller-provided (possibly unaligned) buffers.
pub(crate) type Data = *mut u8;
pub(crate) type Key = *const u8;
pub(crate) mod array;
pub(crate) mod bloom_filter;
pub(crate) mod dispatch;
pub(crate) use crate::shm::hash;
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
#[allow(unsafe_code)]
pub(crate) unsafe fn copy_bytes(dst: Data, src: Key, len: usize) {
    use crate::sys::ShmSlice;
    unsafe { ShmSlice::new(dst, len).copy(ShmSlice::new(src, len)) }
}

record! { MapAttr {
    ty: i32, key_size: u32, value_size: u32, max_ents: u32, flags: u64, ifindex: u32,
    btf_vmlinux_value_type_id: u32, btf_id: u32, btf_key_type_id: u32, btf_value_type_id: u32,
    map_extra: u64, kernel_bpf_map_id: u32, gpu_thread_count: u64,
}, Clone, Copy, Default }
pub(crate) struct BloomFilter<'a> {
    pub bits: crate::sys::ShmSlice<'a>,
    pub seed: u32,
    pub nr_hashes: u32,
    pub algo: u8,
}
record! { MapPlan {
    ty: i32, id: i32, key: u32, size: u32, entries: u32, flags: u64, bytes: usize,
    backend: i32, ncpu: u32, slots: u32, lru: bool, hashes: u8,
}, Default, Clone, Copy }
