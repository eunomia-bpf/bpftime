// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::map::{
    ringbuf::{BUSY, DISCARD, HEADER},
    Data,
};
pub use crate::shm::ring::RingView;
pub(crate) use crate::shm::ring::RingbufFetchCb;
use crate::{bpftime_perf_data, ring_view, Ptr, INVALID};
use core::sync::atomic::{Ordering::*, *};
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<Data, i64> {
    ring_view(fd).reserve(fd, size as usize)
}
pub unsafe fn bpftime_ringbuf_submit(fd: i32, sample: Data, discard: i32) {
    let RingView { data, cap, .. } = ring_view(fd);
    let off = sample.addr().saturating_sub(data.addr());
    return_if!(!sample.cast::<u32>().is_aligned() || !(HEADER..=cap as usize).contains(&off));
    unsafe { publish_record(data.add(off - HEADER).cast(), discard) }
}
pub(crate) unsafe fn publish_record(header: *mut u32, discard: i32) {
    let h = unsafe { AtomicU32::from_ptr(header) };
    let len = h.load(Acquire) & !BUSY;
    h.store(len | if discard != 0 { DISCARD } else { 0 }, Release);
}
/// Drain committed records, invoking `cb` per payload. Stop at a BUSY header
/// or negative callback and return the count or that negative error.
pub(crate) unsafe fn poll_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    return_if!(cb.is_none(), INVALID);
    ring_view(fd).consume(ctx, cb)
}
pub fn bpftime_ready(fd: i32) -> bool {
    if let Some(sw) = unsafe { bpftime_perf_data(fd).as_ref() } {
        return sw
            .ring()
            .is_some_and(|r| r.head.load(Acquire) != r.tail.load(Acquire));
    }
    ring_view(fd).consume(core::ptr::null_mut(), None) > 0
}
