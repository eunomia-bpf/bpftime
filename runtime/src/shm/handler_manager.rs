/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Only LIVE slots are visible. PREPARING writers own a private payload;
//! reset can revoke their ticket. BUSY protects in-place writes and teardown.
//! RESERVED holds a complete payload that reset can reclaim before publish.

use crate::sys::{EBUSY, ENOSPC};
use core::sync::atomic::{AtomicU64, Ordering::*};
pub(crate) type Slots<'a> = &'a [AtomicU64];
const FREE: u64 = 0;
const RESERVED: u64 = 1;
const LIVE: u64 = 2;
const BUSY: u64 = 3;
const PREPARING: u64 = 7;
const STATE: u64 = 7;
const GENERATION: u64 = u32::MAX as u64 & !STATE;

// Publish ownership in the same CAS as BUSY. A crash cannot leave a gap
// between taking the slot and identifying its writer.
fn busy(word: u64) -> u64 {
    (crate::sys::os::local_pid() as u64) << 32 | (word & GENERATION) | BUSY
}
fn next(word: u64) -> u64 {
    word.wrapping_add(STATE + 1) & GENERATION
}
impl super::segment::Mapped {
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) fn handler(&self, fd: i32, kind: i32) -> Option<&crate::Handler> {
        return_if!(live(self.table, fd) == 0, None);
        // LIVE checks the index and publishes the initialized slot until close.
        let h = unsafe { &*self.slot(fd) };
        (kind == 0 || h.kind == kind).then_some(h)
    }
}

fn status(table: Slots<'_>, fd: i32) -> Option<u64> {
    Some(table.get(fd as usize)?.load(Acquire))
}
pub fn is_free(table: Slots<'_>, fd: i32) -> bool {
    status(table, fd).is_some_and(|w| w & STATE == FREE)
}
pub fn live(table: Slots<'_>, fd: i32) -> u64 {
    status(table, fd).filter(|w| w & STATE == LIVE).unwrap_or(0)
}

/// Scan in fd order, skipping free slots and writers still initializing payloads.
pub fn next_live(table: Slots<'_>, start: usize) -> i32 {
    (start..table.len())
        .find(|&i| live(table, i as i32) != 0)
        .map_or(-1, |i| i as i32)
}
/// Advance the generation on teardown or replacement, including same-epoch reuse.
fn transition(table: Slots<'_>, fd: i32, from: u64, to: u64) -> Option<u64> {
    let slot = table.get(fd as usize)?;
    let old = slot.load(Acquire);
    return_if!(old & STATE != from, None);
    let next = match to {
        BUSY => busy(old),
        FREE => next(old),
        PREPARING if from == BUSY => next(old) | to,
        _ => old & GENERATION | to,
    };
    slot.compare_exchange(old, next, AcqRel, Acquire).ok()?;
    Some(next)
}
pub fn claim_live(table: Slots<'_>, fd: i32) -> bool {
    transition(table, fd, LIVE, BUSY).is_some()
}

/// Keep the old payload intact and exclude reset until the host decides
/// whether to replace the descriptor. Only a dead writer may be displaced.
pub fn replace(table: Slots<'_>, fd: i32, apply: impl FnOnce(bool) -> i32) -> i32 {
    let slot = some_or_return!(table.get(fd as usize), -ENOSPC as i32);
    let old = slot.load(Acquire);
    return_if!(!matches!(old & STATE, FREE | LIVE), -EBUSY as i32);
    let claim = slot.compare_exchange(old, busy(old), AcqRel, Acquire);
    return_if!(claim.is_err(), -EBUSY as i32);
    let rc = apply(old & STATE == LIVE);
    slot.store(if rc < 0 { old } else { next(old) | LIVE }, Release);
    rc
}

pub fn prepare(table: Slots<'_>, fd: i32, replacing: bool) -> u64 {
    let from = if replacing { BUSY } else { FREE };
    transition(table, fd, from, PREPARING).unwrap_or(0)
}

/// Only a matching ticket can install the payload or abandon preparation.
pub fn finish(table: Slots<'_>, fd: i32, ticket: u64, install: bool) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    let next = if install { busy(ticket) } else { next(ticket) };
    ticket & STATE == PREPARING && slot.compare_exchange(ticket, next, AcqRel, Acquire).is_ok()
}
pub fn installed(table: Slots<'_>, fd: i32) -> bool {
    transition(table, fd, BUSY, RESERVED).is_some()
}

/// Cancel private preparation or take exclusive ownership of a complete payload.
/// Teardown advances the generation before any delayed publisher can reuse the fd.
pub fn claim_reset(table: Slots<'_>, fd: i32) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    slot.try_update(AcqRel, Acquire, |word| match word & STATE {
        PREPARING => Some(next(word)),
        // Payload may be partially written or already disposed. Never drop it twice.
        BUSY if crate::sys::shm::dead((word >> 32) as i32) => Some(next(word)),
        RESERVED | LIVE => Some(busy(word)),
        _ => None,
    })
    .is_ok_and(|word| matches!(word & STATE, RESERVED | LIVE))
}

pub fn clear(table: Slots<'_>, fd: i32) {
    transition(table, fd, BUSY, FREE);
}
pub fn publish(table: Slots<'_>, fd: i32, ticket: u64) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    let from = ticket & !STATE | RESERVED;
    let to = ticket & !STATE | LIVE;
    slot.compare_exchange(from, to, Release, Acquire).is_ok()
}
#[test]
fn cancelled_writer_cannot_install_over_a_new_reservation() {
    let table = [AtomicU64::new(0)];
    let old = prepare(&table, 0, false);
    assert!(!claim_reset(&table, 0));
    assert!(!publish(&table, 0, old));
    let new = prepare(&table, 0, false);
    assert_ne!(old, new);
    assert!(!finish(&table, 0, old, true));
    assert!(!finish(&table, 0, old, false));
    assert!(finish(&table, 0, new, true));
    assert!(!claim_reset(&table, 0));
    assert!(!publish(&table, 0, old));
    assert!(installed(&table, 0));
    assert!(publish(&table, 0, new));
    assert!(!publish(&table, 0, new));
}
