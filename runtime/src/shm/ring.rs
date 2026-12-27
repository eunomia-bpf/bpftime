/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Byte positions in a power-of-two ring and BPF ring/queue/stack protocol
//! over caller-owned preallocated shared memory. Callers publish only after writing.
use super::lock::ShmLockGuard;
use crate::map::{Data, Key};
use crate::sys::{
    align_up, atom64, atomic_load_bytes, atomic_store_bytes, Input, E2BIG, EBUSY, EINVAL, ENOENT,
    ENOSPC,
};
use crate::{logger::MAX, LogRecord, Ptr, INVALID};
use core::ops::Range;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering::*};

pub const BUSY: u32 = 1 << 31;
pub(crate) const DISCARD: u32 = 1 << 30;
pub(crate) const HEADER: usize = 8;
fn record_size(size: usize) -> Result<usize, i64> {
    return_if!(size >= DISCARD as usize, Err(-E2BIG));
    Ring::record_size(HEADER, size).ok_or(-E2BIG)
}
// Both fixed-slot producers scan a full lap before attempting recovery.
pub(crate) fn scan(start: usize, cap: usize) -> impl Iterator<Item = (usize, bool)> {
    (0..2 * cap).map(move |i| ((start + i) & (cap - 1), i >= cap))
}

pub(crate) struct Ring(usize);

impl Ring {
    pub fn new(cap: usize) -> Option<Self> {
        cap.is_power_of_two().then_some(Self(cap))
    }
    pub fn record_size(header: usize, payload: usize) -> Option<usize> {
        align_up(header.checked_add(payload)?, 8)
    }
    pub fn span(&self, pos: u64) -> (usize, usize) {
        let offset = pos as usize & (self.0 - 1);
        (offset, self.0 - offset)
    }
    // Split samples keep one byte free. Contiguous writers include any tail padding in n.
    pub fn end(&self, head: u64, tail: u64, n: usize, slack: usize) -> Result<u64, i64> {
        let end = head
            .checked_add(n as u64)
            .filter(|_| tail <= head)
            .ok_or(-EINVAL)?;
        return_if!(end - tail > (self.0 - slack) as u64, Err(-ENOSPC));
        Ok(end)
    }
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[allow(unsafe_code)]
    #[inline]
    pub unsafe fn write(&self, base: Data, pos: u64, src: Key, len: usize) {
        return_if!(len == 0);
        let (off, first) = self.span(pos);
        unsafe { core::ptr::copy_nonoverlapping(src, base.add(off), len.min(first)) };
        if len > first {
            unsafe { core::ptr::copy_nonoverlapping(src.add(first), base, len - first) };
        }
    }
}
pub fn query(tail: &AtomicU64, head: &AtomicU64, capacity: u32, flags: u64) -> u64 {
    let consumed = tail.load(Acquire);
    match flags {
        0 => head.load(Acquire).wrapping_sub(consumed),
        1 => capacity as u64,
        2 => consumed,
        3 => head.load(Acquire),
        _ => 0,
    }
}

// The private cursor and in-flight claims fit in the producer page after
// the mapped head. Only the interval from reserve to BUSY needs a slot.
const SLOTS: usize = 128;
const SHIFT: u32 = SLOTS.trailing_zeros() - 3;
const fn position(cursor: u64) -> u64 {
    (cursor >> SHIFT) & !7
}
record! { Claims { cursor:AtomicU64, slots:[Claim;SLOTS] } }
record! { Claim { owner:AtomicU64, start:AtomicU64, end:AtomicU64 } }
#[cfg(target_os = "linux")]
pub fn abandoned(owner: u64) -> bool {
    owner & 1 != 0
        && owner >> 32 == crate::sys::os::procfs::pid_namespace()
        && crate::sys::shm::dead((owner as u32 >> 1) as i32)
}
#[cfg(not(target_os = "linux"))]
fn abandoned(_: u64) -> bool {
    false
}
impl Claims {
    // The CAS selects both the end (in eight-byte units) and the winner.
    // Before replacing it, any producer can finish recording that end.
    // A delayed helper cannot roll back a slot reused on a later lap.
    fn confirm(&self) -> u64 {
        let cursor = self.cursor.load(Acquire);
        let end = &self.slots[cursor as usize % SLOTS].end;
        if end.load(Acquire) < position(cursor) {
            // Give the winner a chance to finish its store before helping.
            core::hint::spin_loop();
            end.fetch_max(position(cursor), AcqRel);
        }
        cursor
    }
}

pub(crate) type RingbufFetchCb = extern "C" fn(Ptr, Ptr, usize) -> i32;
record! { RingView { data:Data, tail:*mut u64, head:*mut u64, cap:u32 }, Default }
type Parts<'a> = (Ring, &'a AtomicU64, &'a AtomicU64, &'a Claims);
impl RingView {
    // The producer page contains the head and the private claim table.
    #[allow(unsafe_code)]
    #[inline(always)]
    fn parts(&self) -> Option<Parts<'_>> {
        return_if!(self.cap < HEADER as u32, None);
        let ring = Ring::new(self.cap as usize)?;
        let (tail, head) = unsafe { (atom64(self.tail), atom64(self.head)) };
        let claims = unsafe { &*self.head.add(1).cast() };
        Some((ring, tail, head, claims))
    }
    #[inline(always)]
    fn slot_ptr(&self, off: usize, shadow: bool) -> Option<Data> {
        let cap = self.cap as usize;
        let ok = !self.data.is_null()
            && self.data.addr() & 7 == 0
            && off & 7 == 0
            && cap.checked_sub(off)? >= HEADER;
        ok.then(|| self.data.wrapping_add(if shadow { cap + off } else { off }))
    }
    // Padded records leave the second half for ready ends and odd owner tags.
    #[allow(unsafe_code)]
    #[inline(always)]
    fn tag(&self, off: usize) -> Option<&AtomicU64> {
        self.slot_ptr(off, true).map(|p| unsafe { &*p.cast() })
    }
    #[allow(unsafe_code)]
    #[inline(always)]
    fn record_hdr(&self, off: usize) -> Option<&[AtomicU32; 2]> {
        self.slot_ptr(off, false).map(|p| unsafe { &*p.cast() })
    }
    fn ready_end(&self, off: usize, pos: u64) -> Option<u64> {
        let end = self.tag(off)?.load(Acquire);
        (end > pos && end & 7 == 0).then_some(end)
    }
    // Order ready tags before checking head and vice versa. Both producers
    // and the consumer can finish publishing a run of ready records.
    fn advance(&self, ring: &Ring, head: &AtomicU64, claims: &Claims) {
        loop {
            fence(SeqCst);
            let pos = head.load(Acquire);
            return_if!(pos & 7 != 0 || pos >= position(claims.cursor.load(Acquire)));
            let publish = |end| head.compare_exchange(pos, end, AcqRel, Acquire).is_ok();
            return_if!(!self.ready_end(ring.span(pos).0, pos).is_some_and(publish));
        }
    }
    #[inline]
    pub(crate) fn claim(&self, size: usize) -> Result<(Parts<'_>, Range<u64>, &Claim), i64> {
        let parts = self.parts().ok_or(-EINVAL)?;
        let (ref ring, tail, _, claims) = parts;
        #[cfg(target_os = "linux")]
        let owner = (crate::sys::os::procfs::pid_namespace() << 32)
            | ((crate::local_identity() as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        let n = record_size(size)?;
        return_if!(n > ring.0, Err(-E2BIG));
        // Spread consecutive thread IDs across cache lines. Only the second
        // pass checks for producers that died before winning their CAS.
        let (index, claim) = scan((owner as usize >> 1) % SLOTS * 3, SLOTS)
            .find_map(|(index, reclaim)| {
                let c = &claims.slots[index];
                let old = c.owner.load(Acquire);
                if old != 0 {
                    return_if!(!reclaim || !abandoned(old), None);
                    claims.confirm();
                    // A winning span stays reserved until the consumer passes it.
                    let end = c.end.load(Acquire);
                    return_if!(end > c.start.load(Acquire).max(tail.load(Acquire)), None);
                }
                c.owner.compare_exchange(old, owner, AcqRel, Relaxed).ok()?;
                Some((index, c))
            })
            .ok_or(-EBUSY)?;
        loop {
            let (cons, cursor) = (tail.load(Acquire), claims.confirm());
            let pos = position(cursor);
            // Insert tail padding so the record stays contiguous.
            let remaining = ring.span(pos).1;
            let padding = if remaining < n { remaining } else { 0 };
            // A packed cursor must leave room for the winning slot index.
            let end = ring.end(pos, cons, padding + n, 0).unwrap_or(u64::MAX);
            if end > u64::MAX >> SHIFT {
                claim.owner.store(0, Release);
                return Err(-ENOSPC);
            }
            claim.start.store(pos, Relaxed);
            let next = (end << SHIFT) | index as u64;
            let cas = claims
                .cursor
                .compare_exchange_weak(cursor, next, AcqRel, Acquire);
            if cas.is_ok() {
                // Helpers need an RMW only if we stop between the CAS and this store.
                claim.end.store(end, Release);
                return Ok((parts, pos + padding as u64..end, claim));
            }
        }
    }
    pub(crate) fn reserve(&self, fd: i32, size: usize) -> Result<Data, i64> {
        let ((ring, _, head, claims), slot, claim) = self.claim(size)?;
        // Only the reserving writer touches the fd before releasing the header.
        let publish = |off: usize, len| {
            if let Some([header, id]) = self.record_hdr(off) {
                id.store(fd as u32, Relaxed);
                header.store(len, Release);
            }
        };
        let start = claim.start.load(Relaxed);
        let (first, remaining) = ring.span(start);
        if start < slot.start {
            publish(first, (remaining - HEADER) as u32 | DISCARD);
        }
        let off = ring.span(slot.start).0;
        #[cfg(target_os = "linux")]
        if size != 0 {
            if let Some(tag) = self.tag(off + HEADER) {
                tag.store(claim.owner.load(Acquire), Release);
            }
        }
        publish(off, size as u32 | BUSY);
        // Publish directly when there is no gap. Otherwise leave a ready end tag.
        let direct = head.load(Acquire) == start;
        if let Some(dst) = if direct { Some(head) } else { self.tag(first) } {
            dst.store(slot.end, Release);
        }
        claim.owner.store(0, Release);
        self.advance(&ring, head, claims);
        Ok(self.data.wrapping_add(off + HEADER))
    }

    // Readiness observes the same BUSY and recovery decisions without advancing either cursor.
    #[inline(always)]
    pub(crate) fn consume(&self, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
        let (ring, tail, head, claims) = some_or_return!(self.parts(), INVALID);
        let (mut cons, mut count) = (tail.load(Acquire), 0i32);
        while cons.is_multiple_of(8) {
            let (off, remaining) = ring.span(cons);
            if cons >= head.load(Acquire) {
                return_if!(position(claims.cursor.load(Acquire)) <= cons, count);
                let ready = || self.ready_end(off, cons).is_some();
                let mut gap = None;
                if !ready() {
                    claims.confirm();
                    gap = claims.slots.iter().find_map(|c| {
                        let end = c.end.load(Acquire);
                        return_if!(end <= cons || c.start.load(Acquire) != cons, None);
                        let owner = c.owner.load(Acquire);
                        (abandoned(owner) && c.owner.load(Acquire) == owner).then_some((end, c))
                    });
                    // A dying writer can publish via head or tag. Recheck both before skipping.
                    let skip = gap.is_some() && !ready() && head.load(Acquire) == cons;
                    return_if!(!skip, count);
                }
                return_if!(cb.is_none(), 1);
                if let Some((end, claim)) = gap {
                    cons = end;
                    head.store(cons, Release);
                    claim.owner.store(0, Release);
                    tail.store(cons, Release);
                }
                self.advance(&ring, head, claims);
                continue;
            }
            let [header, _] = some_or_return!(self.record_hdr(off), count);
            let mut len = header.load(Acquire);
            if len & BUSY != 0 {
                return_if!(len == BUSY || remaining < 2 * HEADER, count);
                let owner = some_or_return!(self.tag(off + HEADER), count).load(Acquire);
                return_if!(!abandoned(owner), count);
                // A final submit may have raced the owner check.
                if header.load(Acquire) != len {
                    continue;
                }
                len = (len & !BUSY) | DISCARD;
            }
            let callback = some_or_return!(cb, 1);
            let size = (len & !DISCARD) as usize;
            let n = record_size(size).ok().filter(|&n| n <= remaining);
            cons = some_or_return!(n.and_then(|n| cons.checked_add(n as u64)), count);
            let mut rc = 0;
            if len & DISCARD == 0 {
                count = count.saturating_add(1);
                rc = callback(ctx, self.data.wrapping_add(off + HEADER).cast(), size);
            }
            tail.store(cons, Release);
            return_if!(rc < 0, rc);
        }
        count
    }
}

// BPF queue and stack operations differ only at the removal end.
// The existing map lock covers both the data and the packed head/count.
// Queue capacity need not be a power of two.
type QueueSlot<'a> = (ShmLockGuard<'a>, Data, Option<u64>, bool);
impl crate::sys::View<'_, crate::Slab> {
    fn queue_op(&self, op: u32, flags: u64, has_val: bool) -> Result<QueueSlot<'_>, i64> {
        let push = matches!(op, 1 | 5);
        return_if!(push && (!has_val || flags & !2 != 0), Err(-EINVAL));
        let guard = self.writer()?;
        let (p, old) = (&self.plan, self.state.load(Acquire));
        let (head, count) = (old as u32, (old >> 32) as u32);
        let (full, bad) = (count == p.entries, head >= p.entries || count > p.entries);
        let (offset, advance, n) = if push {
            return_if!(bad, Err(-EINVAL));
            return_if!(full && flags == 0, Err(-E2BIG));
            (count, full, count + u32::from(!full))
        } else {
            return_if!(bad || count == 0, Err(-ENOENT));
            let stack = p.ty == crate::map::dispatch::STACK;
            (if stack { count - 1 } else { 0 }, !stack, count - 1)
        };
        // Head and logical index each span at most one lap.
        let index = |i: u32| {
            let sum = head as u64 + i as u64;
            sum.checked_sub(p.entries as u64).unwrap_or(sum)
        };
        let row = p.slot(self.bytes(), index(offset) as u32, 0)?;
        let next = (!matches!(op, 0 | 6)).then(|| (n as u64) << 32 | index(advance.into()));
        Ok((guard, row, next, push))
    }
    #[allow(unsafe_code)]
    pub(crate) unsafe fn queue(&self, value: Data, op: u32, flags: u64) -> Result<Data, i64> {
        let (_guard, row, next, push) = self.queue_op(op, flags, !value.is_null())?;
        let size = self.plan.size as usize;
        if push {
            unsafe { atomic_store_bytes(row, value, size) };
        } else if !value.is_null() {
            unsafe { atomic_load_bytes(row, value, size) };
        }
        if let Some(state) = next {
            self.state.store(state, Release);
        }
        Ok(row)
    }
}

// Fixed-size log records on the shared byte ring. Producers never retry.
// The position tag distinguishes committed records from earlier laps.
record! { LogRing { head: AtomicU64, tail: AtomicU64, data: [AtomicU64; 8192] } }
pub(crate) const STRIDE: usize = 1024;
pub(crate) const LOG_BUSY: u64 = u64::MAX;
impl LogRing {
    fn slot(&self, pos: u64) -> &[AtomicU64; STRIDE / 8] {
        let slots = self.data.as_chunks::<{ STRIDE / 8 }>().0;
        &slots[(pos as usize / STRIDE) % slots.len()]
    }
    pub fn push(&self, level: i32, bytes: &[u8]) -> Option<()> {
        let pos = self.head.load(Acquire);
        return_if!(!pos.is_multiple_of(STRIDE as u64), None);
        let ring = Ring(core::mem::size_of_val(&self.data));
        let end = ring.end(pos, self.tail.load(Acquire), STRIDE, 0).ok()?;
        self.head.compare_exchange(pos, end, AcqRel, Relaxed).ok()?;
        let [tag, kind, words @ ..] = self.slot(pos);
        // A producer that died here costs at most one slot. Never overwrite
        // a suspended writer or let a late writer claim a newer generation.
        let old = tag.load(Acquire);
        return_if!(old > pos, None);
        tag.compare_exchange(old, LOG_BUSY, Acquire, Relaxed).ok()?;
        kind.store(level as u64, Relaxed);
        for (word, buf) in words.iter().zip(Input::Local(bytes).blocks()) {
            word.store(u64::from_ne_bytes(buf), Relaxed);
        }
        tag.store(pos + 1 + bytes.len().min(MAX) as u64, Release);
        Some(())
    }
    pub fn drain(&self, records: &mut [LogRecord]) -> usize {
        let (mut count, start, end) = (0, self.tail.load(Acquire), self.head.load(Acquire));
        let slots = core::mem::size_of_val(&self.data) / STRIDE;
        // Snapshot a bounded batch. Competing readers copy atomic words
        // before advancing the tail. Only the winner returns the copy.
        for pos in (start..end).step_by(STRIDE).take(slots) {
            let record = some_or_return!(records.get_mut(count), count);
            let [tag, kind, words @ ..] = self.slot(pos);
            let len = tag.load(Acquire).wrapping_sub(pos).wrapping_sub(1);
            let mut copy = LogRecord::EMPTY;
            if let Some(out) = copy.data.get_mut(..len as usize) {
                (copy.level, copy.len) = (kind.load(Relaxed) as i32, len as u32);
                let input = words.iter().flat_map(|w| w.load(Relaxed).to_ne_bytes());
                out.iter_mut().zip(input).for_each(|(b, c)| *b = c);
            } else if end - pos <= STRIDE as u64 {
                break;
            }
            let next = pos.wrapping_add(STRIDE as u64);
            let cas = self.tail.compare_exchange(pos, next, AcqRel, Relaxed);
            return_if!(cas.is_err(), count);
            if len <= MAX as u64 {
                *record = copy;
                count += 1;
            }
        }
        count
    }
}
