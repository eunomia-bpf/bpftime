/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Byte positions in a power-of-two ring and BPF ring/queue/stack protocol
//! over caller-owned preallocated shared memory. Callers publish only after writing.
use super::handler_manager::{get, Handler};
use super::{lock::ShmLock, perf::PerfData};
use crate::sys::{align_up, atom64, Input, ShmSlice, View, E2BIG, EBUSY, EINVAL, ENOENT, ENOSPC};
use crate::{logger::MAX, map::Data, ring_view, LogRecord, Ptr, INVALID};
use crate::{AsyncFrame, AsyncRing, AsyncSlot};
use core::ops::Range;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::*};
use core::{cell::UnsafeCell, slice::from_raw_parts_mut};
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
#[allow(unsafe_code)]
impl View<'_, AsyncRing> {
    pub(crate) fn slot(&self, idx: u32) -> Option<&UnsafeCell<AsyncSlot>> {
        let cap = self.capacity as usize;
        unsafe { self.slice_raw(size_of::<AsyncRing>(), cap) }?.get(idx as usize)
    }
    pub(crate) fn flags(&self, idx: u32) -> Option<(&ShmLock, &AtomicU8, &AtomicU8)> {
        let ptr = self.slot(idx)?.get();
        // Never form a shared reference over a producer's mutable payload.
        unsafe { Some((&(*ptr).lock, &(*ptr).frame.ready, &(*ptr).frame.executing)) }
    }
    /// Borrow the thread's leased slot payload while `ready == 0`, then publish it.
    /// Restores the TLS lease slot unconditionally after callback execution.
    pub(crate) fn publish_leased(
        &self,
        tls: &crate::sys::platform::Tls,
        fill: impl FnOnce(&mut AsyncFrame, &mut [u8]) -> bool,
    ) -> bool {
        let saved = tls.slot.replace(-1);
        let slot = u32::try_from(saved).ok();
        let hit = slot.and_then(|idx| self.slot(idx).zip(self.flags(idx)));
        if let Some((ptr, (_, ready, exec))) = hit.filter(|(_, (_, rd, _))| rd.load(Acquire) == 0) {
            let max = self.max_stack_bytes as usize;
            let off = AsyncRing::size(self.capacity as usize, 0) + saved as usize * max;
            // SAFETY: `tls.slot` proves exclusive lease ownership; `ready == 0` excludes readers.
            let stack = unsafe { from_raw_parts_mut(self.offset(off), max) };
            let ok = fill(unsafe { &mut (*ptr.get()).frame }, stack);
            exec.store(0, Relaxed);
            ready.swap(1, AcqRel);
            // Either reset cleared ready or our swap invalidated this old target.
            if !ok {
                ready.store(0, Release);
            }
            self.enqueued.fetch_add(1, Relaxed);
            tls.slot.set(saved);
            return true;
        }
        tls.slot.set(saved);
        self.sync_fallbacks.fetch_add(1, Relaxed);
        false
    }
}
#[allow(unsafe_code)]
pub(crate) fn leave(tls: &crate::sys::platform::Tls) {
    let slot = tls.slot.replace(-1) as u32;
    let cpu = tls.leased.replace(false).then(|| tls.cpu.get() as usize);
    let flags = super::async_ring::ring().and_then(|view| view.flags(slot));
    let cpu_lk = cpu.and_then(|num| super::segment::mapped()?.vcpus().get(num));
    for lk in [flags.map(|(lk, ..)| lk), cpu_lk].into_iter().flatten() {
        unsafe { lk.release() };
    }
    // enter overwrites the preference before a fresh claim.
    tls.init();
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
    pub fn end(&self, head: u64, tail: u64, bytes: usize, slack: usize) -> Result<u64, i64> {
        let end = head.checked_add(bytes as u64).ok_or(-EINVAL)?;
        return_if!(tail > head, Err(-EINVAL));
        return_if!(end - tail > (self.0 - slack) as u64, Err(-ENOSPC));
        Ok(end)
    }
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[inline]
    pub fn write(&self, base: ShmSlice<'_>, pos: u64, src: &[u8]) {
        return_if!(src.is_empty());
        let (off, first) = self.span(pos);
        let (head, tail) = src.split_at(src.len().min(first));
        base.range(off, head.len()).store(head);
        if !tail.is_empty() {
            base.range(0, tail.len()).store(tail);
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
fn local_owner() -> u64 {
    #[cfg(not(target_os = "linux"))]
    let owner = 1;
    #[cfg(target_os = "linux")]
    let owner = (crate::sys::os::procfs::pid_namespace() << 32)
        | ((crate::local_identity() as u32 as u64) << 1)
        | 1;
    owner
}
fn transfer_owner(owner: &AtomicU64, expected: u64) -> bool {
    owner
        .compare_exchange(expected, local_owner(), AcqRel, Acquire)
        .is_ok()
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
record! { RingView { data: Data, tail: *mut u64, head: *mut u64, cap: u32 }, Default }
type Parts<'a> = (Ring, &'a AtomicU64, &'a AtomicU64, &'a Claims);
#[allow(unsafe_code)]
impl RingView {
    // The producer page contains the head and the private claim table.
    #[inline(always)]
    pub(crate) fn parts(&self) -> Option<Parts<'_>> {
        let ok = self.cap >= HEADER as u32 && !self.tail.is_null() && !self.head.is_null();
        let ring = ok.then(|| Ring::new(self.cap as usize)).flatten()?;
        let (tail, head) = unsafe { (atom64(self.tail), atom64(self.head)) };
        Some((ring, tail, head, unsafe { &*self.head.add(1).cast() }))
    }
    pub(crate) fn query(&self, flags: u64) -> u64 {
        let (_, tail, head, _) = some_or_return!(self.parts(), 0);
        query(tail, head, self.cap, flags)
    }
    // Padded records leave the second half for ready ends and odd owner tags.
    #[inline(always)]
    fn slot_ref<T>(&self, off: usize, shadow: bool) -> Option<&T> {
        let cap = self.cap as usize;
        let aligned = !self.data.is_null() && (self.data.addr() | off) & 7 == 0;
        let addr = self.data.wrapping_add(if shadow { cap + off } else { off });
        (aligned && cap.checked_sub(off)? >= HEADER).then(|| unsafe { &*addr.cast() })
    }
    fn ready_end(&self, off: usize, pos: u64) -> Option<u64> {
        let end = self.slot_ref::<AtomicU64>(off, true)?.load(Acquire);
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
        let owner = local_owner();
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
        let cur = &claims.cursor;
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
            let cas = cur.compare_exchange_weak(cursor, next, AcqRel, Acquire);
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
            if let Some([header, id]) = self.slot_ref::<[AtomicU32; 2]>(off, false) {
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
            if let Some(tag) = self.slot_ref::<AtomicU64>(off + HEADER, true) {
                tag.store(claim.owner.load(Acquire), Release);
            }
        }
        publish(off, size as u32 | BUSY);
        // Publish directly when there is no gap. Otherwise leave a ready end tag.
        let same = head.load(Acquire) == start;
        let dst = same.then_some(head).or_else(|| self.slot_ref(first, true));
        if let Some(word) = dst {
            word.store(slot.end, Release);
        }
        claim.owner.store(0, Release);
        self.advance(&ring, head, claims);
        Ok(self.data.wrapping_add(off + HEADER))
    }
    #[inline(always)]
    pub(crate) fn consume(&self, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
        let (ring, tail, head, claims) = some_or_return!(self.parts(), INVALID);
        let (mut cons, mut count) = (tail.load(Acquire), 0i32);
        while cons.is_multiple_of(8) {
            let (off, remaining) = ring.span(cons);
            let prod = head.load(Acquire);
            return_if!(cons > prod, count);
            if cons == prod {
                return_if!(position(claims.cursor.load(Acquire)) <= cons, count);
                let ready = || self.ready_end(off, cons).is_some();
                if !ready() {
                    claims.confirm();
                    let gap = claims.slots.iter().find_map(|claim| {
                        let end = claim.end.load(Acquire);
                        return_if!(end <= cons || claim.start.load(Acquire) != cons, None);
                        let owner = claim.owner.load(Acquire);
                        (abandoned(owner)
                            && claim.start.load(Acquire) == cons
                            && claim.end.load(Acquire) == end
                            && claim.owner.load(Acquire) == owner)
                            .then_some((end, claim, owner))
                    });
                    if let Some((end, claim, owner)) = gap {
                        let (total, wrap_size) = (end - cons, remaining as u64);
                        let padding = if total > wrap_size { wrap_size } else { 0 };
                        let payload = total.checked_sub(padding + HEADER as u64);
                        let record_offset = ring.span(cons + padding).0;
                        let record = payload.zip(self.slot_ref::<AtomicU32>(record_offset, false));
                        let pad = padding
                            .checked_sub(HEADER as u64)
                            .zip(self.slot_ref::<AtomicU32>(off, false));
                        if !transfer_owner(&claim.owner, owner) {
                            continue;
                        }
                        if !ready() && head.load(Acquire) == cons {
                            if let Some((payload, header)) = record {
                                if let Some((pad_len, pad_header)) = pad {
                                    pad_header.store(pad_len as u32 | DISCARD, Release);
                                }
                                header.store(payload as u32 | DISCARD, Release);
                                let _ = head.compare_exchange(cons, end, AcqRel, Acquire);
                            }
                        }
                        claim.owner.store(0, Release);
                    }
                }
                self.advance(&ring, head, claims);
                return_if!(head.load(Acquire) <= cons, count);
                continue;
            }
            let [header, _] = some_or_return!(self.slot_ref::<[AtomicU32; 2]>(off, false), count);
            let mut len = header.load(Acquire);
            if len & BUSY != 0 {
                return_if!(len == BUSY || remaining < 2 * HEADER, count);
                let slot = some_or_return!(self.slot_ref::<AtomicU64>(off + HEADER, true), count);
                let owner = slot.load(Acquire);
                return_if!(!abandoned(owner), count);
                let discarded = (len & !BUSY) | DISCARD;
                if !transfer_owner(slot, owner)
                    || header
                        .compare_exchange(len, discarded, AcqRel, Acquire)
                        .is_err()
                {
                    continue;
                }
                len = discarded;
            }
            let size = (len & !DISCARD) as usize;
            let n = record_size(size).ok().filter(|&n| n <= remaining);
            let callback = some_or_return!(cb, 1);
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
    // Validate bounds, then clear BUSY without erasing a recovery DISCARD bit.
    pub(crate) fn submit(&self, addr: usize, discard: i32) {
        let off = addr.saturating_sub(self.data.addr());
        return_if!(!addr.is_multiple_of(4) || !(HEADER..=self.cap as usize).contains(&off));
        let [hdr, _] = some_or_return!(self.slot_ref::<[AtomicU32; 2]>(off - HEADER, false));
        if discard != 0 {
            hdr.fetch_or(DISCARD, Release);
        }
        hdr.fetch_and(!BUSY, Release);
    }
}
pub fn bpftime_ringbuf_submit(fd: i32, sample: Data, discard: i32) {
    ring_view(fd).submit(sample.addr(), discard);
}
/// Drain committed records, invoking `cb` per payload. Stop at a BUSY header
/// or negative callback and return the count or that negative error.
pub(crate) fn poll_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    cb.map_or(INVALID, |func| ring_view(fd).consume(ctx, Some(func)))
}
pub fn bpftime_ready(fd: i32) -> bool {
    match get(fd, 4).and_then(Handler::perf).and_then(PerfData::ring) {
        Some(ring) => ring.head.load(Acquire) != ring.tail.load(Acquire),
        None => ring_view(fd).consume(Ptr::default(), None) > 0,
    }
}
// BPF queue and stack operations differ only at the removal end.
// The existing map lock covers both the data and the packed head/count.
// Queue capacity need not be a power of two.
impl crate::sys::View<'_, crate::Slab> {
    pub(crate) fn queue(
        &self,
        src: Option<Input<'_>>,
        dst: Option<ShmSlice<'_>>,
        op: u32,
        flags: u64,
        sys: bool,
    ) -> Result<Data, i64> {
        let push = matches!(op, 1 | 5);
        return_if!(push && (src.is_none() || flags & !2 != 0), Err(-EINVAL));
        let _guard = self.writer(sys)?;
        let (plan, old) = (&self.plan, self.state.load(Acquire));
        let (head, count) = (old as u32, (old >> 32) as u32);
        let full = count == plan.entries;
        let bad = head >= plan.entries || count > plan.entries;
        let (offset, advance, next_cnt) = if push {
            return_if!(bad, Err(-EINVAL));
            return_if!(full && flags == 0, Err(-E2BIG));
            (count, full, count + u32::from(!full))
        } else {
            return_if!(bad || count == 0, Err(-ENOENT));
            let stack = plan.ty == crate::map::dispatch::STACK;
            (if stack { count - 1 } else { 0 }, !stack, count - 1)
        };
        // Head and logical index each span at most one lap.
        let index = |step: u32| {
            let sum = head as u64 + step as u64;
            sum.checked_sub(plan.entries as u64).unwrap_or(sum)
        };
        let bytes = self.bytes();
        let row_ptr = plan.slot(bytes, index(offset) as u32, 0)?;
        let off = row_ptr.addr().wrapping_sub(bytes.ptr().addr());
        let row = bytes.range(off, plan.size as usize);
        if push {
            row.copy(src.ok_or(-EINVAL)?);
        } else if let Some(out) = dst {
            out.copy(row.input());
        }
        let next = (next_cnt as u64) << 32 | index(advance.into());
        if !matches!(op, 0 | 6) {
            self.state.store(next, Release);
        }
        Ok(row.ptr())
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
                (*record, count) = (copy, count + 1);
            }
        }
        count
    }
}
static LOG_BOUND: AtomicBool = AtomicBool::new(false);
// Pair unbind and the reader/writer check with active ring access in one total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn bind_log_ring(bound: bool) -> bool {
    bpftime_vm::set_error_log(|msg| log_emit(4, msg));
    LOG_BOUND.store(bound, SeqCst);
    DRAINS.load(SeqCst) == 0
}
pub(crate) fn with_log_ring<R: Default>(func: impl FnOnce(&LogRing) -> R) -> R {
    DRAINS.fetch_add(1, SeqCst);
    // Unbinding clears the gate and waits for DRAINS == 0 before unmapping.
    let on = LOG_BOUND.load(SeqCst);
    let seg = on.then(super::segment::mapped).flatten();
    let out = seg.map_or_else(R::default, |hdr| func(&hdr.log));
    DRAINS.fetch_sub(1, SeqCst);
    out
}
pub fn log_emit(level: i32, data: &[u8]) {
    with_log_ring(|ring| _ = ring.push(level, data));
}
pub fn drain_logs(out: &mut [LogRecord]) -> usize {
    return_if!(out.is_empty(), 0);
    with_log_ring(|ring| ring.drain(out))
}
