// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::map::{
    ringbuf::{self, Claim, Claims, BUSY, DISCARD, HEADER},
    Data,
};
use crate::shm::ring::{Reservation, Ring};
use crate::sys::{atom64, EINVAL};
use crate::{bpftime_perf_data, ring_view, Ptr, INVALID};
use core::sync::atomic::{Ordering::*, *};
pub(crate) type RingbufFetchCb = extern "C" fn(Ptr, Ptr, usize) -> i32;
record! { RingView { data:Data, tail:*mut u64, head:*mut u64, cap:u32 }, Default }
impl RingView {
    // The producer page contains the head and the private claim table.
    fn parts(&self) -> Option<(Ring, &AtomicU64, &AtomicU64, &Claims)> {
        return_if!(self.cap < HEADER as u32, None);
        let ring = Ring::new(self.cap as usize)?;
        let claims = unsafe { &*self.head.add(1).cast() };
        unsafe { Some((ring, atom64(self.tail), atom64(self.head), claims)) }
    }
    // Padded records leave the second half for ready ends and odd owner tags.
    fn tag(&self, off: usize) -> &AtomicU64 {
        unsafe { &*self.data.add(self.cap as usize + off).cast() }
    }
    fn advance(&self, ring: &Ring, head: &AtomicU64, claims: &Claims) {
        loop {
            // Order ready tags before checking head and vice versa.
            fence(SeqCst);
            let pos = head.load(Acquire);
            let claimed = claims.position();
            let mut end = pos;
            while end < claimed {
                let next = self.tag(ring.offset(end)).load(Acquire);
                if next <= end || next & 7 != 0 {
                    break;
                }
                end = next;
            }
            return_if!(end == pos || head.compare_exchange(pos, end, AcqRel, Acquire).is_err());
        }
    }
    pub(crate) fn claim(&self, size: usize) -> Result<(Ring, Reservation, &Claim), i64> {
        let (ring, tail, _, claims) = self.parts().ok_or(-EINVAL)?;
        #[cfg(target_os = "linux")]
        let owner = (crate::sys::os::procfs::pid_namespace() << 32)
            | ((unsafe { crate::local_identity() } as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        let (slot, claim) = claims.reserve(&ring, tail, size, owner)?;
        Ok((ring, slot, claim))
    }
    fn record(&self, off: usize) -> u32 {
        let header = unsafe { &*self.data.add(off).cast::<AtomicU32>() };
        let len = header.load(Acquire);
        #[cfg(target_os = "linux")]
        if len & BUSY != 0
            && len != BUSY
            && off + 2 * HEADER <= self.cap as usize
            && ringbuf::abandoned(self.tag(off + HEADER).load(Acquire))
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
    let (ring, slot, claim) = r.claim(size as usize)?;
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
    let (_, _, head, claims) = r.parts().ok_or(-EINVAL)?;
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
    let r = ring_view(fd);
    let ((ring, tail, head, claims), callback) = some_or_return!(r.parts().zip(cb), INVALID);
    let mut cons = tail.load(Acquire);
    let mut count = 0i32;
    while cons.is_multiple_of(8) {
        let (off, remaining) = ring.span(cons);
        if cons >= head.load(Acquire) {
            if let Some((next, claim)) =
                some_or_return!(claims.recover(cons, head, r.tag(off)), count)
            {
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
    let r = ring_view(fd);
    let (ring, tail, head, claims) = some_or_return!(r.parts(), false);
    let pos = tail.load(Acquire);
    return_if!(pos & 7 != 0, false);
    let off = ring.offset(pos);
    return_if!(pos < head.load(Acquire), r.record(off) & BUSY == 0);
    claims.recover(pos, head, r.tag(off)).is_some()
}
