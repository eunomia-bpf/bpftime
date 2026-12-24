// SPDX-License-Identifier: MIT
use core::sync::atomic::{AtomicI32, Ordering::*};

// A full table lets the caller reclaim dead processes and retry.
pub fn insert(slots: &[AtomicI32], pid: i32) -> bool {
    loop {
        let mut free = None;
        for slot in slots {
            match slot.load(Acquire) {
                old if old == pid => return true,
                0 if free.is_none() => free = Some(slot),
                _ => {}
            }
        }
        // Rescan on a lost race so a second writer cannot insert a duplicate.
        let slot = some_or_return!(free, false);
        return_if!(slot.compare_exchange(0, pid, AcqRel, Acquire).is_ok(), true);
    }
}

// Racing inserts and removals can transiently leave more than one match.
pub fn remove(slots: &[AtomicI32], pid: i32) -> bool {
    slots.iter().fold(false, |removed, slot| {
        removed
            | (slot.load(Acquire) == pid && slot.compare_exchange(pid, 0, AcqRel, Acquire).is_ok())
    })
}

// Only probe for stale PIDs on a full table. Never evict a reused slot.
pub fn add(slots: &[AtomicI32], pid: i32) -> bool {
    return_if!(insert(slots, pid), true);
    for slot in slots {
        let old = slot.load(Acquire);
        if old > 0 && crate::sys::shm::dead(old) {
            let _ = slot.compare_exchange(old, 0, AcqRel, Acquire);
        }
    }
    insert(slots, pid)
}
