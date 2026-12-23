// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{
    bpftime_perf_data,
    map::ringbuf::{self, BUSY, DISCARD, HEADER},
    perf_ready, ring_view,
    shm::{self, ring::Ring, segment},
    sys::{self, load32, load64, store32, store64, EINVAL},
    Ptr, INVALID,
};
use core::sync::atomic::{Ordering::*, *};
#[repr(C)]
#[derive(Default)]
pub struct RingView {
    pub(crate) data: *mut u8,
    pub tail: *mut u64,
    pub head: *mut u64,
    pub(crate) cap: u32,
}
pub(crate) type RingbufFetchCb = extern "C" fn(Ptr, Ptr, usize) -> i32;
impl RingView {
    fn ring(&self) -> Option<Ring> {
        ringbuf::ring(self.data, self.tail, self.head, self.cap)
    }
    unsafe fn claims(&self) -> &ringbuf::Claims {
        unsafe { &*self.head.add(1).cast() }
    }
    // The second half is unused by padded records. Aligned tags are ready
    // ends and odd words identify the writer of a nonempty record.
    unsafe fn tag(&self, offset: usize) -> &AtomicU64 {
        unsafe { sys::atom64(self.data.add(self.cap as usize + offset).cast()) }
    }
    unsafe fn advance(&self, ring: &Ring) {
        let head = unsafe { sys::atom64(self.head) };
        loop {
            // Order a ready tag before checking head, and each head update
            // before checking the next tag, so the two stores cannot both be missed.
            core::sync::atomic::fence(Ordering::SeqCst);
            let pos = head.load(Acquire);
            let claimed = unsafe { self.claims() }.position();
            let mut end = pos;
            while end < claimed {
                let next = unsafe { self.tag(ring.offset(end)) }.load(Acquire);
                if next <= end || next & 7 != 0 {
                    break;
                }
                end = next;
            }
            if end == pos || head.compare_exchange(pos, end, AcqRel, Acquire).is_err() {
                break;
            }
        }
    }
    pub(crate) unsafe fn claim(
        &self,
        size: usize,
    ) -> Result<(Ring, shm::ring::Reservation, &ringbuf::Claim), i64> {
        let ring = self.ring().ok_or(-EINVAL)?;
        #[cfg(target_os = "linux")]
        let owner = (crate::prog::helpers::identity::pid_namespace() << 32)
            | ((unsafe { crate::local_identity() } as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        unsafe { self.claims() }
            .reserve(&ring, unsafe { sys::atom64(self.tail) }, size, owner)
            .map(|(slot, claim)| (ring, slot, claim))
    }
    unsafe fn record(&self, off: usize) -> u32 {
        let header = unsafe { self.data.add(off) }.cast();
        let len = unsafe { load32(header) };
        #[cfg(target_os = "linux")]
        if len & BUSY != 0
            && len != BUSY
            && off + 2 * HEADER <= self.cap as usize
            && ringbuf::abandoned(unsafe { self.tag(off + HEADER) }.load(Acquire))
        {
            // A final submit may have raced the owner check.
            let last = unsafe { load32(header) };
            return if last == len {
                (len & !BUSY) | DISCARD
            } else {
                last
            };
        }
        len
    }
    // A dying writer may have published via either the head or a ready
    // tag. Recheck both before skipping its claim.
    unsafe fn gap(&self, ring: &Ring, pos: u64) -> Option<(u64, Option<&ringbuf::Claim>)> {
        return_if!(unsafe { self.claims() }.position() <= pos, None);
        let tag = unsafe { self.tag(ring.offset(pos)) };
        let ready = || {
            let end = tag.load(Acquire);
            end > pos && end & 7 == 0
        };
        return_if!(ready(), Some((pos, None)));
        let (end, claim) = unsafe { self.claims() }.gap(pos)?;
        (!ready() && unsafe { load64(self.head) } == pos).then_some((end, Some(claim)))
    }
}
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<*mut u8, i64> {
    let r = ring_view(fd);
    let size = size as usize;
    let (ring, slot, claim) = unsafe { r.claim(size) }?;
    let data = r.data;
    let publish = |off: usize, len| {
        let header = unsafe { data.add(off) }.cast::<u32>();
        unsafe { header.add(1).write(fd as u32) };
        unsafe { store32(header, len) };
    };
    let offset = if slot.padding == 0 { slot.offset } else { 0 };
    #[cfg(target_os = "linux")]
    if size != 0 {
        unsafe { r.tag(offset + HEADER) }.store(claim.owner.load(Acquire), Release);
    }
    if slot.padding != 0 {
        publish(slot.offset, (slot.padding - HEADER) as u32 | DISCARD);
    }
    publish(offset, size as u32 | BUSY);
    let head = unsafe { sys::atom64(r.head) };
    let start = claim.start.load(Ordering::Relaxed);
    // No other writer can advance past our start until we leave a ready
    // tag. Publish directly when there is no gap.
    if head.load(Acquire) == start {
        head.store(slot.end, Release);
    } else {
        unsafe { r.tag(slot.offset) }.store(slot.end, Release);
    }
    claim.release();
    unsafe { r.advance(&ring) };
    Ok(unsafe { data.add(offset + HEADER) })
}
pub unsafe fn bpftime_ringbuf_submit(fd: i32, sample: *mut u8, discard: i32) {
    let RingView { data, cap, .. } = ring_view(fd);
    let offset = (sample as usize).saturating_sub(data as usize);
    return_if!(
        data.is_null()
            || !(HEADER..=cap as usize).contains(&offset)
            || !sample.cast::<u32>().is_aligned()
    );
    unsafe { publish_record(data.add(offset - HEADER).cast(), discard) };
}
pub(crate) unsafe fn publish_record(header: *mut u32, discard: i32) {
    let len = unsafe { load32(header) } & !BUSY;
    unsafe { store32(header, len | if discard != 0 { DISCARD } else { 0 }) };
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
pub(crate) unsafe fn poll_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    let r = ring_view(fd);
    let (ring, callback) = some_or_return!(r.ring().zip(cb), INVALID);
    let mut cons = unsafe { load64(r.tail) };
    let mut count = 0i32;
    while cons.is_multiple_of(8) {
        let off = ring.offset(cons);
        if cons >= unsafe { load64(r.head) } {
            let Some((next, claim)) = (unsafe { r.gap(&ring, cons) }) else {
                break;
            };
            if let Some(claim) = claim {
                cons = next;
                unsafe { store64(r.head, cons) };
                claim.release();
                unsafe { store64(r.tail, cons) };
            }
            unsafe { r.advance(&ring) };
            continue;
        }
        let len = unsafe { r.record(off) };
        if len & BUSY != 0 {
            break;
        }
        let size = (len & !DISCARD) as usize;
        let n = ringbuf::record_size(size)
            .ok()
            .filter(|&n| n <= r.cap as usize - off);
        let Some(next) = n.and_then(|n| cons.checked_add(n as u64)) else {
            break;
        };
        cons = next;
        let rc = if len & DISCARD == 0 {
            count = count.saturating_add(1);
            callback(ctx, unsafe { r.data.add(off + HEADER) }.cast(), size)
        } else {
            0
        };
        unsafe { store64(r.tail, cons) };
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
            return load64(b.add(1024).cast()) != load64(b.add(1032).cast());
        }
        let r = ring_view(fd);
        let ring = some_or_return!(r.ring(), false);
        let cons = load64(r.tail);
        return_if!(!cons.is_multiple_of(8), false);
        if cons < load64(r.head) {
            r.record(ring.offset(cons)) & BUSY == 0
        } else {
            r.gap(&ring, cons).is_some()
        }
    }
}
