// SPDX-License-Identifier: MIT

//! Byte positions in a power-of-two ring. Callers publish only after writing.
use crate::map::{
    ringbuf::{record_size, HEADER},
    Data,
};
use crate::sys::{align_up, atom64, E2BIG, EBUSY, EINVAL, ENOSPC};
use core::sync::atomic::{fence, AtomicU64, Ordering::*};
pub(crate) struct Ring(usize);
pub(crate) enum Wrap {
    /// Insert tail padding so the record stays contiguous.
    Pad,
    /// Split the record across the end, keeping one byte free.
    Split,
}
record! { Reservation { offset:usize, padding:usize, end:u64 } }
impl Ring {
    pub fn new(cap: usize) -> Option<Self> {
        cap.is_power_of_two().then_some(Self(cap))
    }
    pub fn record_size(header: usize, payload: usize) -> Option<usize> {
        align_up(header.checked_add(payload)?, 8)
    }
    pub fn offset(&self, pos: u64) -> usize {
        pos as usize & (self.0 - 1)
    }
    pub fn span(&self, pos: u64) -> (usize, usize) {
        let offset = self.offset(pos);
        (offset, self.0 - offset)
    }
    pub fn reserve(&self, head: u64, tail: u64, n: usize, wrap: Wrap) -> Result<Reservation, i64> {
        let (offset, remaining) = self.span(head);
        let split = matches!(wrap, Wrap::Split);
        return_if!(n > self.0, Err(if split { -ENOSPC } else { -E2BIG }));
        let limit = self.0 - usize::from(split);
        let padding = remaining * usize::from(!split && n > remaining);
        let invalid = if split { -EINVAL } else { -ENOSPC };
        let start = head.checked_add(padding as u64).ok_or(invalid)?;
        let used = start.checked_sub(tail).ok_or(invalid)?;
        return_if!(n > limit || used > (limit - n) as u64, Err(-ENOSPC));
        let end = start.checked_add(n as u64).ok_or(invalid)?;
        Ok(Reservation {
            offset,
            padding,
            end,
        })
    }
}
pub fn query(tail: &AtomicU64, head: &AtomicU64, capacity: u32, flags: u64) -> u64 {
    match flags {
        0 => {
            let consumed = tail.load(Acquire);
            head.load(Acquire).wrapping_sub(consumed)
        }
        1 => capacity as u64,
        2 => tail.load(Acquire),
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
impl Claim {
    pub fn release(&self) {
        self.owner.store(0, Release);
    }
}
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
type Gap<'a> = Option<(u64, &'a Claim)>;
impl Claims {
    // The CAS selects both the end (in eight-byte units) and the winner.
    // Before replacing it, any producer can finish recording that end.
    // A delayed helper cannot roll back a slot reused on a later lap.
    fn confirm(&self) -> u64 {
        let cursor = self.cursor.load(Acquire);
        let last = &self.slots[cursor as usize % SLOTS];
        if last.end.load(Acquire) < position(cursor) {
            // Give the winner a chance to finish its store before helping.
            core::hint::spin_loop();
            last.end.fetch_max(position(cursor), AcqRel);
        }
        cursor
    }
    pub fn position(&self) -> u64 {
        position(self.cursor.load(Acquire))
    }
    fn reserve(
        &self,
        ring: &Ring,
        tail: &AtomicU64,
        n: usize,
        owner: u64,
    ) -> Result<(Reservation, &Claim), i64> {
        // Spread consecutive thread IDs across cache lines. Only the second
        // pass checks for producers that died before winning their CAS.
        let start = (owner as usize >> 1) % SLOTS * 3;
        let (index, claim) = (0..2 * SLOTS)
            .find_map(|i| {
                let index = (start + i) % SLOTS;
                let c = &self.slots[index];
                let old = c.owner.load(Acquire);
                if old != 0 {
                    return_if!(i < SLOTS || !abandoned(old), None);
                    self.confirm();
                    let end = c.end.load(Acquire);
                    // A winning span stays reserved until the consumer passes it.
                    let won = end > c.start.load(Acquire);
                    return_if!(won && end > tail.load(Acquire), None);
                }
                c.owner.compare_exchange(old, owner, AcqRel, Relaxed).ok()?;
                Some((index, c))
            })
            .ok_or(-EBUSY)?;
        loop {
            let cons = tail.load(Acquire);
            let cursor = self.confirm();
            let pos = position(cursor);
            let slot = match ring.reserve(pos, cons, n, Wrap::Pad) {
                Ok(slot) if slot.end <= u64::MAX >> SHIFT => slot,
                result => {
                    claim.release();
                    return Err(result.err().unwrap_or(-ENOSPC));
                }
            };
            claim.start.store(pos, Relaxed);
            let next = (slot.end << SHIFT) | index as u64;
            let won = self
                .cursor
                .compare_exchange_weak(cursor, next, AcqRel, Acquire);
            if won.is_ok() {
                // Helpers need an RMW only if we stop between the CAS and this store.
                claim.end.store(slot.end, Release);
                return Ok((slot, claim));
            }
        }
    }
    // A dying writer can publish via head or tag. Recheck both before skipping.
    pub fn recover(&self, pos: u64, head: &AtomicU64, tag: &AtomicU64) -> Option<Gap<'_>> {
        return_if!(self.position() <= pos, None);
        let ready = || {
            let end = tag.load(Acquire);
            end > pos && end & 7 == 0
        };
        return_if!(ready(), Some(None));
        self.confirm();
        let gap = self.slots.iter().find_map(|c| {
            let end = c.end.load(Acquire);
            let owner = c.owner.load(Acquire);
            (end > pos
                && c.start.load(Acquire) == pos
                && abandoned(owner)
                && c.owner.load(Acquire) == owner)
                .then_some((end, c))
        })?;
        (!ready() && head.load(Acquire) == pos).then_some(Some(gap))
    }
}

record! { RingView { data:Data, tail:*mut u64, head:*mut u64, cap:u32 }, Default }
type Parts<'a> = (Ring, &'a AtomicU64, &'a AtomicU64, &'a Claims);
impl RingView {
    // The producer page contains the head and the private claim table.
    #[allow(unsafe_code)]
    #[inline(always)]
    pub(crate) fn parts(&self) -> Option<Parts<'_>> {
        return_if!(self.cap < HEADER as u32, None);
        let ring = Ring::new(self.cap as usize)?;
        let claims = unsafe { &*self.head.add(1).cast() };
        unsafe { Some((ring, atom64(self.tail), atom64(self.head), claims)) }
    }
    // Padded records leave the second half for ready ends and odd owner tags.
    #[allow(unsafe_code)]
    pub(crate) fn tag(&self, off: usize) -> &AtomicU64 {
        unsafe { &*self.data.add(self.cap as usize + off).cast() }
    }
    pub(crate) fn advance(&self, ring: &Ring, head: &AtomicU64, claims: &Claims) {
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
    #[allow(unsafe_code)]
    #[inline]
    pub(crate) fn claim(&self, size: usize) -> Result<(Parts<'_>, Reservation, &Claim), i64> {
        let parts = self.parts().ok_or(-EINVAL)?;
        let (ring, tail, _, claims) = &parts;
        #[cfg(target_os = "linux")]
        let owner = (crate::sys::os::procfs::pid_namespace() << 32)
            | ((unsafe { crate::local_identity() } as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        let (slot, claim) = claims.reserve(ring, tail, record_size(size)?, owner)?;
        Ok((parts, slot, claim))
    }
}

pub(crate) enum Transfer {
    Push(bool),
    Peek,
    Pop,
}
// The existing map lock covers both the data and the packed head/count.
// Queue capacity need not be a power of two.
impl crate::sys::View<'_, crate::Slab> {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn transfer(
        &self,
        value: Data,
        op: Transfer,
        stack: bool,
    ) -> Result<Data, i64> {
        use crate::sys::{atomic_load_bytes, atomic_store_bytes, ENOENT};
        let lock = self.locks().first().ok_or(-EINVAL)?;
        let _guard = lock.acquire().map_err(i64::from)?;
        let (p, state) = (&self.plan, &self.state);
        let old = state.load(Acquire);
        let (head, count) = (old as u32, (old >> 32) as u32);
        let invalid = head >= p.entries || count > p.entries;
        let full = count == p.entries;
        let (offset, advance, n) = if let Transfer::Push(overwrite) = op {
            return_if!(invalid, Err(-EINVAL));
            return_if!(full && !overwrite, Err(-E2BIG));
            (count, full, count + u32::from(!full))
        } else {
            return_if!(invalid || count == 0, Err(-ENOENT));
            (if stack { count - 1 } else { 0 }, !stack, count - 1)
        };
        let index = |i: u32| {
            let sum = head as u64 + i as u64;
            sum.checked_sub(p.entries as u64).unwrap_or(sum)
        };
        let size = p.size as usize;
        let p = self.bytes().range(index(offset) as usize * size, size);
        return_if!(p.0.is_empty(), Err(-EINVAL));
        if matches!(op, Transfer::Push(_)) {
            unsafe { atomic_store_bytes(p.ptr(), value, size) };
        } else if !value.is_null() {
            unsafe { atomic_load_bytes(p.ptr(), value, size) }
        }
        if !matches!(op, Transfer::Peek) {
            state.store((n as u64) << 32 | index(advance.into()), Release);
        }
        Ok(p.ptr())
    }
}

// Fixed log records share the same reservation geometry. A position tag
// distinguishes committed records from abandoned slots on earlier laps.
use crate::{logger::MAX, LogRecord};
pub(crate) const STRIDE: usize = 1024;
pub(crate) const BUSY: u64 = u64::MAX;
record! { LogRing { head: AtomicU64, tail: AtomicU64, data: [AtomicU64; 8192] } }
impl LogRing {
    pub fn slots(&self) -> usize {
        self.data.len() / (STRIDE / 8)
    }
    fn slot(&self, pos: u64) -> &[AtomicU64; STRIDE / 8] {
        let slots = self.data.as_chunks::<{ STRIDE / 8 }>().0;
        &slots[(pos as usize / STRIDE) % slots.len()]
    }
    pub fn push(&self, level: i32, bytes: &[u8]) -> Option<()> {
        let pos = self.head.load(Acquire);
        return_if!(!pos.is_multiple_of(STRIDE as u64), None);
        let ring = Ring::new(core::mem::size_of_val(&self.data))?;
        let slot = ring
            .reserve(pos, self.tail.load(Acquire), STRIDE, Wrap::Pad)
            .ok()?;
        self.head
            .compare_exchange(pos, slot.end, AcqRel, Relaxed)
            .ok()?;
        let [tag, kind, words @ ..] = self.slot(pos);
        // A producer that died here costs at most one slot. Never overwrite
        // a suspended writer or let a late writer claim a newer generation.
        let old = tag.load(Acquire);
        return_if!(old > pos, None);
        tag.compare_exchange(old, BUSY, Acquire, Relaxed).ok()?;
        kind.store(level as u64, Relaxed);
        let mut input = bytes.iter().copied();
        for word in words.iter().take(bytes.len().div_ceil(8)) {
            let buf = core::array::from_fn(|_| input.next().unwrap_or(0));
            word.store(u64::from_ne_bytes(buf), Relaxed);
        }
        tag.store(pos + 1 + bytes.len().min(MAX) as u64, Release);
        Some(())
    }
    pub fn drain(&self, records: &mut [LogRecord]) -> usize {
        let mut count = 0;
        let mut pos = self.tail.load(Acquire);
        let end = self.head.load(Acquire);
        // Snapshot a bounded batch. Competing readers copy atomic words
        // before advancing the tail. Only the winner returns the copy.
        for _ in 0..self.slots() {
            return_if!(pos >= end, count);
            let out = some_or_return!(records.get_mut(count), count);
            let [tag, kind, words @ ..] = self.slot(pos);
            let len = tag.load(Acquire).wrapping_sub(pos).wrapping_sub(1);
            let mut record = LogRecord::EMPTY;
            if let Some(bytes) = record.data.get_mut(..len as usize) {
                record.level = kind.load(Relaxed) as i32;
                record.len = len as u32;
                let input = words.iter().flat_map(|w| w.load(Relaxed).to_ne_bytes());
                bytes.iter_mut().zip(input).for_each(|(b, c)| *b = c);
            } else if end - pos <= STRIDE as u64 {
                break;
            }
            let next = pos.wrapping_add(STRIDE as u64);
            let advanced = self.tail.compare_exchange(pos, next, AcqRel, Relaxed);
            return_if!(advanced.is_err(), count);
            if len <= MAX as u64 {
                *out = record;
                count += 1;
            }
            pos = next;
        }
        count
    }
}
