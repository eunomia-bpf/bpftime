/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Flat handler slot occupancy table: the `no_std`, no-`alloc` port of the
//! C++ handler-manager find / is-allocated / reserve / publish / clear logic.
//! One byte per fd: `0` free, `1` reserved (initializing), `2` live. Readers
//! only observe `2` as allocated; writers atomically reserve `0 -> 1` before
//! touching payload and publish `2` only after initialization succeeds.

#![forbid(unsafe_code)]
use crate::sys::{EEXIST, ENOSPC};
use core::sync::atomic::{AtomicU8, Ordering::*};
const SLOT_FREE: u8 = 0;
const SLOT_RESERVED: u8 = 1;
const SLOT_LIVE: u8 = 2;

/// Out-of-range or reserved-but-uninitialized fds read as not allocated.
pub fn is_allocated(table: &[AtomicU8], fd: i32) -> i32 {
    table
        .get(fd as usize)
        .is_some_and(|slot| slot.load(Acquire) == SLOT_LIVE) as i32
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
pub fn next_live(table: &[AtomicU8], start: usize) -> i32 {
    table
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, slot)| slot.load(Acquire) == SLOT_LIVE)
        .map_or(-1, |(fd, _)| fd as i32)
}

/// Lowest free (`0`) slot, or `-1` when no free slot remains.
pub fn find_free(table: &[AtomicU8]) -> i32 {
    table
        .iter()
        .position(|slot| slot.load(Acquire) == SLOT_FREE)
        .map_or(-1, |fd| fd as i32)
}

// Hook-backed handles must own a kernel descriptor. Standalone handles
// count down from the high end, skipping process-local epoll slots.
pub fn allocate(
    table: &[AtomicU8],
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
            if is_allocated(table, fd) == 0 {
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
        .find(|(i, s)| s.load(Acquire) == SLOT_FREE && !epoll(*i as i32))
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

/// Atomically reserve `fd` (`0 -> 1`) before writing payload: `-ENOSPC` or `-EEXIST`.
pub fn reserve(table: &[AtomicU8], fd: i32) -> i32 {
    let Some(slot) = table.get(fd as usize) else {
        return -ENOSPC as i32;
    };
    slot.compare_exchange(SLOT_FREE, SLOT_RESERVED, AcqRel, Acquire)
        .map_or(-EEXIST as i32, |_| fd)
}

/// Publish a reserved slot after initialization, or clear a live or rolled-back
/// slot. Out-of-range updates are no-ops.
pub fn publish(table: &[AtomicU8], fd: i32, live: bool) {
    if let Some(slot) = table.get(fd as usize) {
        slot.store(if live { SLOT_LIVE } else { SLOT_FREE }, Release);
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
