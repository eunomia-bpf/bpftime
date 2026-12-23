// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{
    bpftime_perf_data,
    map::ringbuf::{self, Claim, Claims, BUSY, DISCARD, HEADER},
    map::Data,
    perf_ready, ring_view,
    shm::ring::{Reservation, Ring},
    shm::segment,
    sys::{atom64, load64, store32, EINVAL},
    Ptr, INVALID,
};
use core::sync::atomic::{Ordering::*, *};
#[repr(C)]
#[derive(Default)]
pub struct RingView {
    pub(crate) data: Data,
    pub tail: *mut u64,
    pub head: *mut u64,
    pub(crate) cap: u32,
}
pub(crate) type RingbufFetchCb = extern "C" fn(Ptr, Ptr, usize) -> i32;
impl RingView {
    fn ring(&self) -> Option<Ring> {
        ringbuf::ring(self.data, self.tail, self.head, self.cap)
    }
    // Claims follow the aligned head in the same live producer page.
    unsafe fn claims(&self) -> &Claims {
        unsafe { &*self.head.add(1).cast() }
    }
    // The second half is unused by padded records. Aligned tags are ready
    // ends and odd words identify the writer of a nonempty record.
    fn tag(&self, offset: usize) -> *mut u64 {
        self.data.wrapping_add(self.cap as usize + offset).cast()
    }
    unsafe fn advance(&self, ring: &Ring) {
        let (head, claims) = unsafe { (atom64(self.head), self.claims()) };
        loop {
            // Order a ready tag before checking head, and each head update
            // before checking the next tag, so the two stores cannot both be missed.
            fence(SeqCst);
            let pos = head.load(Acquire);
            let claimed = claims.position();
            let mut end = pos;
            while end < claimed {
                let next = unsafe { load64(self.tag(ring.offset(end))) };
                if next <= end || next & 7 != 0 {
                    break;
                }
                end = next;
            }
            return_if!(end == pos || head.compare_exchange(pos, end, AcqRel, Acquire).is_err());
        }
    }
    pub(crate) unsafe fn claim(&self, size: usize) -> Result<(Ring, Reservation, &Claim), i64> {
        let ring = self.ring().ok_or(-EINVAL)?;
        #[cfg(target_os = "linux")]
        let owner = (crate::prog::helpers::identity::pid_namespace() << 32)
            | ((unsafe { crate::local_identity() } as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        let (claims, tail) = unsafe { (self.claims(), atom64(self.tail)) };
        claims
            .reserve(&ring, tail, size, owner)
            .map(|(slot, claim)| (ring, slot, claim))
    }
    unsafe fn record(&self, off: usize) -> u32 {
        let header = unsafe { AtomicU32::from_ptr(self.data.add(off).cast()) };
        let len = header.load(Acquire);
        #[cfg(target_os = "linux")]
        if len & BUSY != 0
            && len != BUSY
            && off + 2 * HEADER <= self.cap as usize
            && ringbuf::abandoned(unsafe { load64(self.tag(off + HEADER)) })
        {
            // A final submit may have raced the owner check.
            let last = header.load(Acquire);
            return_if!(last == len, (len & !BUSY) | DISCARD);
            return last;
        }
        len
    }
}
impl Claims {
    // A dying writer may have published via either the head or a ready
    // tag. Recheck both before skipping its claim.
    fn recover(
        &self,
        pos: u64,
        head: &AtomicU64,
        tag: &AtomicU64,
    ) -> Option<(u64, Option<&Claim>)> {
        return_if!(self.position() <= pos, None);
        let ready = || {
            let end = tag.load(Acquire);
            end > pos && end & 7 == 0
        };
        return_if!(ready(), Some((pos, None)));
        let (end, claim) = self.gap(pos)?;
        (!ready() && head.load(Acquire) == pos).then_some((end, Some(claim)))
    }
}
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<Data, i64> {
    let r = ring_view(fd);
    let size = size as usize;
    let (ring, slot, claim) = unsafe { r.claim(size) }?;
    // Only the reserving writer touches the fd before releasing the header.
    let publish = |off: usize, len| unsafe {
        let header = r.data.add(off).cast::<u32>();
        header.add(1).write(fd as u32);
        store32(header, len);
    };
    let offset = if slot.padding == 0 { slot.offset } else { 0 };
    #[cfg(target_os = "linux")]
    if size != 0 {
        unsafe { atom64(r.tag(offset + HEADER)) }.store(claim.owner.load(Acquire), Release);
    }
    if slot.padding != 0 {
        publish(slot.offset, (slot.padding - HEADER) as u32 | DISCARD);
    }
    publish(offset, size as u32 | BUSY);
    let head = unsafe { atom64(r.head) };
    let start = claim.start.load(Relaxed);
    // No other writer can advance past our start until we leave a ready
    // tag. Publish directly when there is no gap.
    if head.load(Acquire) == start {
        head.store(slot.end, Release);
    } else {
        unsafe { atom64(r.tag(slot.offset)) }.store(slot.end, Release);
    }
    claim.release();
    unsafe { r.advance(&ring) };
    Ok(r.data.wrapping_add(offset + HEADER))
}
pub unsafe fn bpftime_ringbuf_submit(fd: i32, sample: Data, discard: i32) {
    let RingView { data, cap, .. } = ring_view(fd);
    let offset = sample.addr().saturating_sub(data.addr());
    return_if!(data.is_null() || !sample.cast::<u32>().is_aligned());
    return_if!(!(HEADER..=cap as usize).contains(&offset));
    unsafe { publish_record(data.add(offset - HEADER).cast(), discard) };
}
pub(crate) unsafe fn publish_record(header: *mut u32, discard: i32) {
    let header = unsafe { AtomicU32::from_ptr(header) };
    let len = header.load(Acquire) & !BUSY;
    header.store(len | if discard != 0 { DISCARD } else { 0 }, Release);
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
pub(crate) unsafe fn poll_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    let r = ring_view(fd);
    let (ring, callback) = some_or_return!(r.ring().zip(cb), INVALID);
    let (head, tail) = unsafe { (atom64(r.head), atom64(r.tail)) };
    let mut cons = tail.load(Acquire);
    let mut count = 0i32;
    while cons.is_multiple_of(8) {
        let (off, remaining) = ring.span(cons);
        if cons >= head.load(Acquire) {
            let (claims, tag) = unsafe { (r.claims(), atom64(r.tag(off))) };
            let (next, claim) = some_or_return!(claims.recover(cons, head, tag), count);
            if let Some(claim) = claim {
                cons = next;
                head.store(cons, Release);
                claim.release();
                tail.store(cons, Release);
            }
            unsafe { r.advance(&ring) };
            continue;
        }
        let len = unsafe { r.record(off) };
        return_if!(len & BUSY != 0, count);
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
    unsafe {
        let sw = bpftime_perf_data(fd);
        if !sw.is_null() {
            return_if!(!perf_ready(sw), false);
            let b = segment::base().wrapping_add((*sw).mapping.offset);
            let head = b.add(1024).cast::<u64>();
            return load64(head) != load64(head.add(1));
        }
        let r = ring_view(fd);
        let ring = some_or_return!(r.ring(), false);
        let cons = load64(r.tail);
        return_if!(!cons.is_multiple_of(8), false);
        let off = ring.offset(cons);
        let head = atom64(r.head);
        return_if!(cons < head.load(Acquire), r.record(off) & BUSY == 0);
        let tag = atom64(r.tag(off));
        r.claims().recover(cons, head, tag).is_some()
    }
}
