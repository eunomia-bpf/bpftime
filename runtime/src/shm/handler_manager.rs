/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Only LIVE slots are visible. PREPARING writers own a private payload;
//! reset can revoke their ticket. BUSY protects in-place writes and teardown.
//! RESERVED holds a complete payload that reset can reclaim before publish.

#![forbid(unsafe_code)]
use crate::sys::ENOSPC;
use core::sync::atomic::{AtomicU64, Ordering::*};
const SLOT_FREE: u64 = 0;
const SLOT_RESERVED: u64 = 1;
const SLOT_LIVE: u64 = 2;
const SLOT_BUSY: u64 = 3;
const SLOT_PREPARING: u64 = 7;
const STATE: u64 = 7;
const GENERATION: u64 = u32::MAX as u64 & !STATE;

// Publish ownership in the same CAS as BUSY. A crash cannot leave a gap
// between taking the slot and identifying its writer.
fn busy(word: u64) -> u64 {
    (crate::ffi::local_pid() as u64) << 32 | (word & GENERATION) | SLOT_BUSY
}
fn next(word: u64) -> u64 {
    word.wrapping_add(STATE + 1) & GENERATION
}
pub fn is_free(table: &[AtomicU64], fd: i32) -> bool {
    table
        .get(fd as usize)
        .is_some_and(|slot| slot.load(Acquire) & STATE == SLOT_FREE)
}
pub fn live(table: &[AtomicU64], fd: i32) -> u64 {
    table
        .get(fd as usize)
        .map(|s| s.load(Acquire))
        .filter(|w| w & STATE == SLOT_LIVE)
        .unwrap_or(0)
}

/// Non-perf links may target an ifindex. Never interpret it as a descriptor.
pub fn link_valid(
    prog: u32,
    perf: Option<u32>,
    is_prog: impl Fn(i32) -> bool,
    is_perf: impl Fn(i32) -> bool,
) -> bool {
    i32::try_from(prog).is_ok_and(is_prog)
        && perf.is_none_or(|fd| i32::try_from(fd).is_ok_and(is_perf))
}

/// Scan in fd order, skipping free slots and writers still initializing payloads.
pub fn next_live(table: &[AtomicU64], start: usize) -> i32 {
    table
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, slot)| slot.load(Acquire) & STATE == SLOT_LIVE)
        .map_or(-1, |(fd, _)| fd as i32)
}
// Hook-backed handles must own a kernel descriptor. Standalone handles
// count down from the high end, skipping process-local epoll slots.
pub fn allocate(
    table: &[AtomicU64],
    reserve: Option<impl Fn(i32) -> i32>,
    release: impl Fn(i32),
    epoll: impl Fn(i32) -> bool,
) -> i32 {
    if let Some(reserve) = reserve {
        let mut floor = 3;
        loop {
            let fd = reserve(floor);
            return_if!(fd < 0, -1);
            if (fd as usize) >= table.len() {
                release(fd);
                break;
            }
            return_if!(is_free(table, fd), fd);
            release(fd);
            floor = fd + 1;
        }
    } else if let Some((fd, _)) = table
        .iter()
        .enumerate()
        .skip(3)
        .rev()
        .find(|(i, s)| s.load(Acquire) & STATE == SLOT_FREE && !epoll(*i as i32))
    {
        return fd as i32;
    }
    -ENOSPC as i32
}
pub fn install(
    request: i32,
    slot: i32,
    make: impl FnOnce(i32) -> i32,
    release: impl FnOnce(i32),
) -> i32 {
    return_if!(slot < 0, slot);
    let rc = make(slot);
    if rc < 0 && request < 0 {
        release(slot);
    }
    rc
}

/// Advance the generation on teardown or replacement, including same-epoch reuse.
fn transition(table: &[AtomicU64], fd: i32, from: u64, to: u64) -> Option<u64> {
    let slot = table.get(fd as usize)?;
    let old = slot.load(Acquire);
    return_if!(old & STATE != from, None);
    let next = match to {
        SLOT_BUSY => busy(old),
        SLOT_FREE => next(old),
        SLOT_PREPARING if from == SLOT_BUSY => next(old) | to,
        _ => old & GENERATION | to,
    };
    slot.compare_exchange(old, next, AcqRel, Acquire)
        .ok()
        .map(|_| next)
}
pub fn claim_live(table: &[AtomicU64], fd: i32) -> bool {
    transition(table, fd, SLOT_LIVE, SLOT_BUSY).is_some()
}

/// Keep the old payload intact and exclude reset until the host decides
/// whether to replace the descriptor. Only a dead writer may be displaced.
pub fn replace(table: &[AtomicU64], fd: i32, apply: impl FnOnce(bool) -> i32) -> i32 {
    let slot = some_or_return!(table.get(fd as usize), -ENOSPC as i32);
    let live = claim_live(table, fd);
    if !live && transition(table, fd, SLOT_FREE, SLOT_BUSY).is_none() {
        return -crate::sys::EBUSY as i32;
    }
    let rc = apply(live);
    let old = slot.load(Acquire);
    slot.store(
        if rc >= 0 {
            next(old) | SLOT_LIVE
        } else {
            old & GENERATION | if live { SLOT_LIVE } else { SLOT_FREE }
        },
        Release,
    );
    rc
}

pub fn prepare(table: &[AtomicU64], fd: i32, replacing: bool) -> u64 {
    let from = if replacing { SLOT_BUSY } else { SLOT_FREE };
    transition(table, fd, from, SLOT_PREPARING).unwrap_or(0)
}

/// Only a matching ticket can install the payload or abandon preparation.
pub fn finish(table: &[AtomicU64], fd: i32, ticket: u64, install: bool) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    let next = if install { busy(ticket) } else { next(ticket) };
    ticket & STATE == SLOT_PREPARING && slot.compare_exchange(ticket, next, AcqRel, Acquire).is_ok()
}
pub fn installed(table: &[AtomicU64], fd: i32) -> bool {
    transition(table, fd, SLOT_BUSY, SLOT_RESERVED).is_some()
}

/// Cancel private preparation or take exclusive ownership of a complete payload.
/// Teardown advances the generation before any delayed publisher can reuse the fd.
pub fn claim_reset(table: &[AtomicU64], fd: i32) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    let mut word = slot.load(Acquire);
    loop {
        let target = match word & STATE {
            SLOT_PREPARING => next(word),
            // Payload may be partially written or already disposed. Never drop it twice.
            SLOT_BUSY if crate::sys::shm::dead((word >> 32) as i32) => next(word),
            SLOT_RESERVED | SLOT_LIVE => busy(word),
            _ => return false,
        };
        match slot.compare_exchange_weak(word, target, AcqRel, Acquire) {
            Ok(_) => return target & STATE == SLOT_BUSY,
            Err(current) => word = current,
        }
    }
}

// Follow tail calls through at most sixteen distinct program arrays.
// A kernel fd or an incomplete chain makes the whole chain ineligible.
pub fn async_flags<
    I: ExactSizeIterator<Item = crate::prog::audit::Insn> + Clone,
    E: Iterator<Item = i32>,
>(
    fd: i32,
    bits: u8,
    entry: bool,
    program: impl Fn(i32, i32) -> Option<(I, i32, bool)>,
    entries: impl Fn(i32) -> Option<E>,
) -> u8 {
    use crate::prog::audit;
    let (code, ty, _) = some_or_return!(program(fd, -1), 0);
    let mut work = [-1; 16];
    let mut matched = false;
    let mut chain = true;
    if bits & 2 != 0 {
        let mut tail = 0;
        fn enqueue<E>(
            code: impl Iterator<Item = crate::prog::audit::Insn>,
            work: &mut [i32],
            tail: &mut usize,
            entries: &impl Fn(i32) -> Option<E>,
        ) -> bool {
            for map in audit::map_fds(code, false) {
                if map < 0 || work.contains(&map) || entries(map).is_none() {
                    continue;
                }
                let next = some_or_return!(work.get_mut(*tail), false);
                *next = map;
                *tail += 1;
            }
            true
        }
        chain = enqueue(code, &mut work, &mut tail, &entries);
        chain &= tail > 0;
        let mut head = 0;
        while chain && head < tail {
            let Some(&map) = work.get(head) else {
                break;
            };
            head += 1;
            let Some(array) = entries(map) else {
                continue;
            };
            for (i, item) in array.enumerate() {
                if item == -1 {
                    continue;
                }
                let Some((next, _, hit)) = program((-2i32).wrapping_sub(item), i as i32) else {
                    chain = false;
                    break;
                };
                let flags = audit::inspect(next.clone(), &[], false).1;
                if flags & 1 == 0
                    || (flags & 2 != 0 && !enqueue(next, &mut work, &mut tail, &entries))
                {
                    chain = false;
                    break;
                }
                matched |= hit;
            }
        }
    }
    let ok = chain && bits & 1 != 0;
    u8::from(chain && matched)
        | (u8::from(ok && entry) << 1)
        | (u8::from(ok) << 2)
        | (u8::from(bits & 4 != 0 && matches!(ty, 2 | 7)) << 3)
}
pub fn clear(table: &[AtomicU64], fd: i32) {
    transition(table, fd, SLOT_BUSY, SLOT_FREE);
}
pub fn publish(table: &[AtomicU64], fd: i32, ticket: u64) -> bool {
    let slot = some_or_return!(table.get(fd as usize), false);
    let generation = ticket & !STATE;
    slot.compare_exchange(
        generation | SLOT_RESERVED,
        generation | SLOT_LIVE,
        Release,
        Acquire,
    )
    .is_ok()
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
