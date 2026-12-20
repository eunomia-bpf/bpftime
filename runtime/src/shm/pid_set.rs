// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicI32, Ordering::*};

// A full table lets the caller reclaim dead processes and retry.
pub fn insert(slots: &[AtomicI32], pid: i32) -> bool {
    loop {
        let mut rest = slots.iter();
        let empty = loop {
            let Some(slot) = rest.next() else {
                return false;
            };
            match slot.load(Acquire) {
                current if current == pid => return true,
                0 => break slot,
                _ => {}
            }
        };
        // After the first vacancy only duplicates matter. Rescan on a lost race.
        if rest.any(|s| s.load(Acquire) == pid)
            || empty.compare_exchange(0, pid, AcqRel, Acquire).is_ok()
        {
            return true;
        }
    }
}

// Racing inserts and removals can transiently leave more than one match.
pub fn remove(slots: &[AtomicI32], pid: i32) -> bool {
    let mut removed = false;
    for slot in slots {
        if slot.load(Acquire) == pid && slot.compare_exchange(pid, 0, AcqRel, Acquire).is_ok() {
            removed = true;
        }
    }
    removed
}
