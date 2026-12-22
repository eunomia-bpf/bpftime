/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! BPF ring protocol over caller-owned preallocated shared memory.
#![forbid(unsafe_code)]
use crate::shm::ring::{Reservation, Ring, Wrap};
use crate::sys::{E2BIG, EBUSY, ENOSPC};
use core::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
pub const BUSY: u32 = 1 << 31;
pub const DISCARD: u32 = 1 << 30;
pub const HEADER: usize = 8;
pub fn record_size(size: usize) -> Result<usize, i64> {
    return_if!(size >= DISCARD as usize, Err(-E2BIG));
    Ring::record_size(HEADER, size).ok_or(-E2BIG)
}
pub fn ring(data: *const u8, tail: *const u64, head: *const u64, size: u32) -> Option<Ring> {
    let cap = size as usize;
    (data as usize).checked_add(cap)?;
    return_if!(
        !data.cast::<u32>().is_aligned()
            || !tail.is_aligned()
            || !head.is_aligned()
            || cap < HEADER,
        None
    );
    Ring::new(data, tail, head, cap)
}

// The private cursor and in-flight claims fit in the producer page after
// the mapped head. Only the interval from reserve to BUSY needs a slot.
const SLOTS: usize = 128;
const SHIFT: u32 = SLOTS.trailing_zeros() - 3;
const fn position(cursor: u64) -> u64 {
    (cursor >> SHIFT) & !7
}
#[repr(C)]
pub struct Claims {
    cursor: AtomicU64,
    slots: [Claim; SLOTS],
}
#[repr(C)]
pub struct Claim {
    pub owner: AtomicU64,
    pub start: AtomicU64,
    end: AtomicU64,
}
impl Claim {
    pub fn release(&self) {
        self.owner.store(0, Release);
    }
}
#[cfg(target_os = "linux")]
pub fn abandoned(owner: u64) -> bool {
    owner & 1 != 0
        && owner >> 32 == crate::prog::helpers::identity::pid_namespace()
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
        let last = &self.slots[cursor as usize % SLOTS];
        if last.end.load(Acquire) < position(cursor) {
            // Give the winner a chance to finish its store before helping.
            core::hint::spin_loop();
            if last.end.load(Acquire) < position(cursor) {
                last.end.fetch_max(position(cursor), AcqRel);
            }
        }
        cursor
    }
    pub fn position(&self) -> u64 {
        position(self.cursor.load(Acquire))
    }
    pub fn reserve(
        &self,
        ring: &Ring,
        tail: &AtomicU64,
        size: usize,
        owner: u64,
    ) -> Result<(Reservation, &Claim), i64> {
        let n = record_size(size)?;
        let vacancy = || {
            (0..SLOTS).find_map(|i| {
                // Spread consecutive thread IDs across cache lines.
                let index = ((owner as usize >> 1) % SLOTS * 3 + i) % SLOTS;
                let c = &self.slots[index];
                (c.owner.load(Relaxed) == 0
                    && c.owner.compare_exchange(0, owner, AcqRel, Relaxed).is_ok())
                .then_some((index, c))
            })
        };
        let (index, claim) = vacancy()
            .or_else(|| {
                // A producer may have exited before its CAS. Never recycle a
                // winning claim whose span is still needed by the consumer.
                for c in &self.slots {
                    let old = c.owner.load(Acquire);
                    if old != 0 && abandoned(old) {
                        self.confirm();
                        let end = c.end.load(Acquire);
                        if end <= c.start.load(Acquire) || end <= tail.load(Acquire) {
                            let _ = c.owner.compare_exchange(old, 0, AcqRel, Relaxed);
                        }
                    }
                }
                vacancy()
            })
            .ok_or(-EBUSY)?;
        loop {
            let cons = tail.load(Acquire);
            let cursor = self.cursor.load(Acquire);
            let pos = position(cursor);
            let slot = match ring.reserve(pos, cons, n, Wrap::Pad) {
                Ok(slot) if slot.end <= u64::MAX >> SHIFT => slot,
                result => {
                    claim.release();
                    return Err(result.err().unwrap_or(-ENOSPC));
                }
            };
            claim.start.store(pos, Relaxed);
            if self.confirm() != cursor {
                core::hint::spin_loop();
                continue;
            }
            let next = (slot.end << SHIFT) | index as u64;
            if self
                .cursor
                .compare_exchange_weak(cursor, next, AcqRel, Acquire)
                .is_ok()
            {
                // Helpers need an RMW only if we stop between the CAS and this store.
                claim.end.store(slot.end, Release);
                return Ok((slot, claim));
            }
        }
    }
    pub fn gap(&self, pos: u64) -> Option<(u64, &Claim)> {
        self.confirm();
        self.slots.iter().find_map(|c| {
            let end = c.end.load(Acquire);
            let owner = c.owner.load(Acquire);
            (end > pos
                && c.start.load(Acquire) == pos
                && abandoned(owner)
                && c.owner.load(Acquire) == owner)
                .then_some((end, c))
        })
    }
}
