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
