// SPDX-License-Identifier: MIT
use core::sync::atomic::{AtomicI32, Ordering::*};

pub fn live(slots: &[AtomicI32]) -> impl Iterator<Item = i32> + '_ {
    slots
        .iter()
        .filter_map(|slot| Some(slot.load(Acquire)).filter(|&pid| pid > 0))
}

// Racing inserts and removals can transiently leave more than one match.
pub fn remove(slots: &[AtomicI32], pid: i32) -> bool {
    let clear = |s: &AtomicI32| {
        s.load(Acquire) == pid && s.compare_exchange(pid, 0, AcqRel, Acquire).is_ok()
    };
    slots.iter().fold(false, |r, s| r | clear(s))
}

// A full table lets the caller reclaim dead processes and retry.
// Only probe for stale PIDs on a full table. Never evict a reused slot.
pub fn add(slots: &[AtomicI32], pid: i32) -> bool {
    return_if!(pid <= 0, false);
    for reclaim in [false, true] {
        loop {
            let mut free = None;
            for slot in slots {
                let mut old = slot.load(Acquire);
                if reclaim && old > 0 && old != pid && crate::sys::shm::dead(old) {
                    let cas = slot.compare_exchange(old, 0, AcqRel, Acquire);
                    old = cas.err().unwrap_or(0);
                }
                return_if!(old == pid, true);
                free = free.or((old == 0).then_some(slot));
            }
            // Rescan on a lost race so a second writer cannot insert a duplicate.
            let Some(slot) = free else { break };
            return_if!(slot.compare_exchange(0, pid, AcqRel, Acquire).is_ok(), true);
        }
    }
    false
}
