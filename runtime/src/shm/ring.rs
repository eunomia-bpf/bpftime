// SPDX-License-Identifier: MIT

//! Byte positions in a power-of-two ring. Callers publish only after writing.
use crate::map::{
    ringbuf::{record_size, HEADER},
    Data,
};
use crate::sys::{align_up, atom64, E2BIG, EBUSY, EINVAL, ENOSPC};
use core::sync::atomic::{fence, AtomicU64, Ordering::*};
// Both fixed-slot producers scan a full lap before attempting recovery.
pub(crate) fn scan(start: usize, capacity: usize) -> impl Iterator<Item = (usize, bool)> {
    let ring = Ring(capacity);
    (0..2 * capacity).map(move |i| (ring.offset((start + i) as u64), i >= capacity))
}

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
        let padding = remaining * usize::from(!split && n > remaining);
        let invalid = if split { -EINVAL } else { -ENOSPC };
        let end = head.checked_add((padding + n) as u64).ok_or(invalid)?;
        return_if!(tail > head, Err(invalid));
        return_if!(
            end - tail > (self.0 - usize::from(split)) as u64,
            Err(-ENOSPC)
        );
        Ok(Reservation {
            offset,
            padding,
            end,
        })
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
fn ready_end(tag: &AtomicU64, pos: u64) -> Option<u64> {
    let end = tag.load(Acquire);
    (end > pos && end & 7 == 0).then_some(end)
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
    // A dying writer can publish via head or tag. Recheck both before skipping.
    pub fn recover(&self, pos: u64, head: &AtomicU64, tag: &AtomicU64) -> Option<Gap<'_>> {
        return_if!(position(self.cursor.load(Acquire)) <= pos, None);
        let ready = || ready_end(tag, pos).is_some();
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
            let claimed = position(claims.cursor.load(Acquire));
            let mut end = pos;
            while end < claimed {
                let tag = self.tag(ring.offset(end));
                let Some(next) = ready_end(tag, end) else {
                    break;
                };
                end = next;
            }
            return_if!(end == pos || head.compare_exchange(pos, end, AcqRel, Acquire).is_err());
        }
    }
    #[allow(unsafe_code)]
    #[inline]
    pub(crate) fn claim(&self, size: usize) -> Result<(Parts<'_>, Reservation, &Claim), i64> {
        let parts = self.parts().ok_or(-EINVAL)?;
        let (ref ring, tail, _, claims) = parts;
        #[cfg(target_os = "linux")]
        let owner = (crate::sys::os::procfs::pid_namespace() << 32)
            | ((unsafe { crate::local_identity() } as u32 as u64) << 1)
            | 1;
        #[cfg(not(target_os = "linux"))]
        let owner = 1;
        let n = record_size(size)?;
        // Spread consecutive thread IDs across cache lines. Only the second
        // pass checks for producers that died before winning their CAS.
        let start = (owner as usize >> 1) % SLOTS * 3;
        let (index, claim) = scan(start, SLOTS)
            .find_map(|(index, reclaim)| {
                let c = &claims.slots[index];
                let old = c.owner.load(Acquire);
                if old != 0 {
                    return_if!(!reclaim || !abandoned(old), None);
                    claims.confirm();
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
            let cursor = claims.confirm();
            let pos = position(cursor);
            // A packed cursor must leave room for the winning slot index.
            let slot = ring
                .reserve(pos, cons, n, Wrap::Pad)
                .and_then(|s| (s.end <= u64::MAX >> SHIFT).then_some(s).ok_or(-ENOSPC))
                .inspect_err(|_| claim.release())?;
            claim.start.store(pos, Relaxed);
            let next = (slot.end << SHIFT) | index as u64;
            let won = claims
                .cursor
                .compare_exchange_weak(cursor, next, AcqRel, Acquire);
            if won.is_ok() {
                // Helpers need an RMW only if we stop between the CAS and this store.
                claim.end.store(slot.end, Release);
                return Ok((parts, slot, claim));
            }
        }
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
        let _guard = self.writer()?;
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
        // Head and logical index each span at most one lap.
        let index = |i: u32| {
            let sum = head as u64 + i as u64;
            sum.checked_sub(p.entries as u64).unwrap_or(sum)
        };
        let size = p.size as usize;
        let row = p
            .slot(self.bytes(), index(offset) as u32, 0)
            .map_err(|_| -EINVAL)?;
        if matches!(op, Transfer::Push(_)) {
            unsafe { atomic_store_bytes(row, value, size) };
        } else if !value.is_null() {
            unsafe { atomic_load_bytes(row, value, size) }
        }
        if !matches!(op, Transfer::Peek) {
            state.store((n as u64) << 32 | index(advance.into()), Release);
        }
        Ok(row)
    }
}
