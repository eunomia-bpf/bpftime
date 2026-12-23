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
#[allow(unsafe_code)]
unsafe fn copy_bytes(dst: Data, src: Key, len: usize) {
    let mut word = [0u8; 8];
    let mut off = 0;
    while off < len {
        let n = (len - off).min(8);
        unsafe { crate::sys::atomic_load_bytes(src.add(off), word.as_mut_ptr(), n) };
        unsafe { crate::sys::atomic_store_bytes(dst.add(off), word.as_ptr(), n) };
        off += n;
    }
}

record! { MapAttr {
    ty: i32, key_size: u32, value_size: u32, max_ents: u32, flags: u64, ifindex: u32,
    btf_vmlinux_value_type_id: u32, btf_id: u32, btf_key_type_id: u32, btf_value_type_id: u32,
    map_extra: u64, kernel_bpf_map_id: u32, gpu_thread_count: u64,
}, Clone, Copy, Default }
record!(QueueStackMap {
    is_stack: bool, value_size: u32, max_entries: u32, data: *mut u8, state: *mut u64,
});
record!(BloomFilter {
    value_size: u32, nr_hashes: u32, seed: u32, bit_mask: u32, algo: u8, bits: *mut u8,
});
record! { MapPlan {
    ty: i32, id: i32, key: u32, size: u32, entries: u32, flags: u64, bytes: usize,
    backend: i32, ncpu: u32, slots: u32, lru: bool, array_kind: u8, hashes: u8,
}, Default, Clone, Copy }
