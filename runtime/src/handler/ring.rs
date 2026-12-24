// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::map::{
    ringbuf::{self, BUSY, DISCARD, HEADER},
    Data,
};
pub use crate::shm::ring::RingView;
use crate::{bpftime_perf_data, ring_view, Ptr, INVALID};
use core::sync::atomic::{Ordering::*, *};
pub(crate) type RingbufFetchCb = extern "C" fn(Ptr, Ptr, usize) -> i32;
impl RingView {
    fn record(&self, off: usize) -> u32 {
        let header = unsafe { &*self.data.add(off).cast::<AtomicU32>() };
        let len = header.load(Acquire);
        #[cfg(target_os = "linux")]
        if len & BUSY != 0
            && len != BUSY
            && off + 2 * HEADER <= self.cap as usize
            && crate::shm::ring::abandoned(self.tag(off + HEADER).load(Acquire))
        {
            // A final submit may have raced the owner check.
            let last = header.load(Acquire);
            return_if!(last == len, (len & !BUSY) | DISCARD);
            return last;
        }
        len
    }
}
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<Data, i64> {
    let r = ring_view(fd);
    let ((ring, _, head, claims), slot, claim) = r.claim(size as usize)?;
    // Only the reserving writer touches the fd before releasing the header.
    let publish = |off: usize, len| {
        let [header, id] = unsafe { &*r.data.add(off).cast::<[AtomicU32; 2]>() };
        id.store(fd as u32, Relaxed);
        header.store(len, Release);
    };
    let off = ring.offset((slot.offset + slot.padding) as u64);
    if slot.padding != 0 {
        publish(slot.offset, (slot.padding - HEADER) as u32 | DISCARD);
    }
    #[cfg(target_os = "linux")]
    if size != 0 {
        r.tag(off + HEADER)
            .store(claim.owner.load(Acquire), Release);
    }
    publish(off, size as u32 | BUSY);
    // Publish directly when there is no gap. Otherwise leave a ready end tag.
    if head.load(Acquire) == claim.start.load(Relaxed) {
        head.store(slot.end, Release);
    } else {
        r.tag(slot.offset).store(slot.end, Release);
    }
    claim.release();
    r.advance(&ring, head, claims);
    Ok(r.data.wrapping_add(off + HEADER))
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
    consume(ring_view(fd), ctx, cb)
}
// Readiness observes the same BUSY and recovery decisions without advancing either cursor.
#[inline(always)]
fn consume(r: RingView, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    let (ring, tail, head, claims) = some_or_return!(r.parts(), INVALID);
    let mut cons = tail.load(Acquire);
    let mut count = 0i32;
    while cons.is_multiple_of(8) {
        let (off, remaining) = ring.span(cons);
        if cons >= head.load(Acquire) {
            let gap = some_or_return!(claims.recover(cons, head, r.tag(off)), count);
            return_if!(cb.is_none(), 1);
            if let Some((next, claim)) = gap {
                cons = next;
                head.store(cons, Release);
                claim.release();
                tail.store(cons, Release);
            }
            r.advance(&ring, head, claims);
            continue;
        }
        let len = r.record(off);
        return_if!(len & BUSY != 0, count);
        let callback = some_or_return!(cb, 1);
        let size = (len & !DISCARD) as usize;
        let n = ringbuf::record_size(size).ok().filter(|&n| n <= remaining);
        cons = some_or_return!(n.and_then(|n| cons.checked_add(n as u64)), count);
        let rc = if len & DISCARD == 0 {
            count = count.saturating_add(1);
            callback(ctx, r.data.wrapping_add(off + HEADER).cast(), size)
        } else {
            0
        };
        tail.store(cons, Release);
        return_if!(rc < 0, rc);
    }
    count
}
pub fn bpftime_ready(fd: i32) -> bool {
    if let Some(sw) = unsafe { bpftime_perf_data(fd).as_ref() } {
        return sw
            .ring()
            .is_some_and(|r| r.head.load(Acquire) != r.tail.load(Acquire));
    }
    consume(ring_view(fd), core::ptr::null_mut(), None) > 0
}
