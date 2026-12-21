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
use core::sync::atomic::{AtomicU32, Ordering::*};
const SLOT_FREE: u32 = 0;
const SLOT_RESERVED: u32 = 1;
const SLOT_LIVE: u32 = 2;
const SLOT_BUSY: u32 = 3;
const SLOT_PREPARING: u32 = 7;
const STATE: u32 = 7;

pub fn is_free(table: &[AtomicU32], fd: i32) -> bool {
    table
        .get(fd as usize)
        .is_some_and(|slot| slot.load(Acquire) & STATE == SLOT_FREE)
}

/// Out-of-range or reserved-but-uninitialized fds read as not allocated.
pub fn is_allocated(table: &[AtomicU32], fd: i32) -> i32 {
    table
        .get(fd as usize)
        .is_some_and(|slot| slot.load(Acquire) & STATE == SLOT_LIVE) as i32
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
pub fn next_live(table: &[AtomicU32], start: usize) -> i32 {
    table
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, slot)| slot.load(Acquire) & STATE == SLOT_LIVE)
        .map_or(-1, |(fd, _)| fd as i32)
}

/// Lowest free (`0`) slot, or `-1` when no free slot remains.
pub fn find_free(table: &[AtomicU32]) -> i32 {
    table
        .iter()
        .position(|slot| slot.load(Acquire) & STATE == SLOT_FREE)
        .map_or(-1, |fd| fd as i32)
}

// Hook-backed handles must own a kernel descriptor. Standalone handles
// count down from the high end, skipping process-local epoll slots.
pub fn allocate(
    table: &[AtomicU32],
    reserve: Option<impl Fn(i32) -> i32>,
    release: impl Fn(i32),
    epoll: impl Fn(i32) -> bool,
) -> i32 {
    if let Some(reserve) = reserve {
        let mut floor = 3;
        loop {
            let fd = reserve(floor);
            if fd < 0 {
                return -1;
            }
            if (fd as usize) >= table.len() {
                release(fd);
                break;
            }
            if is_free(table, fd) {
                return fd;
            }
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
    if slot < 0 {
        return slot;
    }
    let rc = make(slot);
    if rc < 0 && request < 0 {
        release(slot);
    }
    rc
}

/// Keep the generation across teardown. A cancelled writer must never
/// recognize a later reservation of the same fd as its own.
fn transition(table: &[AtomicU32], fd: i32, from: u32, to: u32) -> Option<u32> {
    let slot = table.get(fd as usize)?;
    let old = slot.load(Acquire);
    if old & STATE != from {
        return None;
    }
    let next = (old & !STATE) | to;
    slot.compare_exchange(old, next, AcqRel, Acquire)
        .ok()
        .map(|_| next)
}

pub fn claim_live(table: &[AtomicU32], fd: i32) -> bool {
    transition(table, fd, SLOT_LIVE, SLOT_BUSY).is_some()
}

/// Keep the old payload intact and exclude reset until the host decides
/// whether to replace the descriptor. BUSY cannot be cancelled.
pub fn replace(table: &[AtomicU32], fd: i32, apply: impl FnOnce(bool) -> i32) -> i32 {
    if fd as usize >= table.len() {
        return -ENOSPC as i32;
    }
    let live = claim_live(table, fd);
    if !live && transition(table, fd, SLOT_FREE, SLOT_BUSY).is_none() {
        return -crate::sys::EBUSY as i32;
    }
    let rc = apply(live);
    let state = if rc >= 0 || live {
        SLOT_LIVE
    } else {
        SLOT_FREE
    };
    transition(table, fd, SLOT_BUSY, state);
    rc
}

pub fn prepare(table: &[AtomicU32], fd: i32, replacing: bool) -> u32 {
    let from = if replacing { SLOT_BUSY } else { SLOT_FREE };
    transition(table, fd, from, SLOT_PREPARING).unwrap_or(0)
}

/// Only a matching ticket can install the payload or abandon preparation.
pub fn finish(table: &[AtomicU32], fd: i32, ticket: u32, install: bool) -> bool {
    let Some(slot) = table.get(fd as usize) else {
        return false;
    };
    let next = if install {
        (ticket & !STATE) | SLOT_BUSY
    } else {
        ticket.wrapping_add(1) // advance generation and become FREE
    };
    ticket & STATE == SLOT_PREPARING && slot.compare_exchange(ticket, next, AcqRel, Acquire).is_ok()
}

pub fn installed(table: &[AtomicU32], fd: i32) -> bool {
    transition(table, fd, SLOT_BUSY, SLOT_RESERVED).is_some()
}

/// Cancel private preparation or take exclusive ownership of a complete payload.
/// Advance the generation so a delayed publisher cannot publish a reused fd.
pub fn claim_reset(table: &[AtomicU32], fd: i32) -> bool {
    let Some(slot) = table.get(fd as usize) else {
        return false;
    };
    let mut word = slot.load(Acquire);
    loop {
        let next = (word | STATE).wrapping_add(1);
        let target = match word & STATE {
            SLOT_PREPARING => next,
            SLOT_RESERVED | SLOT_LIVE => next | SLOT_BUSY,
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
    let Some((code, ty, _)) = program(fd, -1) else {
        return 0;
    };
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
                let Some(next) = work.get_mut(*tail) else {
                    return false;
                };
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
                let flags = audit::inspect(next.clone(), &[], false, false).1;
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

pub fn clear(table: &[AtomicU32], fd: i32) {
    transition(table, fd, SLOT_BUSY, SLOT_FREE);
}

pub fn publish(table: &[AtomicU32], fd: i32, ticket: u32) -> bool {
    let Some(slot) = table.get(fd as usize) else {
        return false;
    };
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
    let table = [AtomicU32::new(0)];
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
