// SPDX-License-Identifier: MIT
//! Each atomic binding holds a program slot and signed target. Only owned
//! references cross the descriptor lookup. Slots never move, even after close.
use super::*;
use core::sync::atomic::{AtomicPtr, AtomicU32};
pub(super) const PROGRAM: i32 = i32::MIN;
const MAX: usize = 1 << 20; // MAX_MAX_FD_COUNT
const WRITING: u32 = u32::MAX;
struct Slot {
    refs: AtomicU32,
    value: AtomicPtr<ProgState>,
}
static SLOTS: [Slot; MAX] = [const {
    Slot {
        refs: AtomicU32::new(0),
        value: AtomicPtr::new(null_mut()),
    }
}; MAX];
// Each outstanding replacement contributes MAX + its source number. The
// sum identifies the source when there is one writer, and is >= 2*MAX when
// there are several. Completing a call removes its contribution and advances
// the revision, so a reader can detect a replacement even after it finished.
const WRITER: u64 = MAX as u64;
const REVISION: u64 = 1 << 44;
// The low word needs 21 bits for slot+1. Stamp even a replacement by
// the same binding so a slower writer cannot commit across that update.
const STAMP: u64 = 2 * MAX as u64;
const STAMP_MASK: u64 = (u32::MAX as u64) & !(STAMP - 1);
struct Descriptor {
    binding: AtomicU64,
    changes: AtomicU64,
}
static FDS: [Descriptor; MAX] = [const {
    Descriptor {
        binding: AtomicU64::new(0),
        changes: AtomicU64::new(0),
    }
}; MAX];

pub(super) struct Lease(usize, &'static Slot);
impl Lease {
    pub(super) fn new(p: *mut ProgState) -> Option<Self> {
        let (i, s) = SLOTS.iter().enumerate().find(|(_, s)| {
            s.refs
                .compare_exchange(0, WRITING, Acquire, Relaxed)
                .is_ok()
        })?;
        s.value.store(p, Relaxed);
        s.refs.store(1, Release);
        Some(Self(i, s))
    }
    pub(super) fn program(&self) -> *mut ProgState {
        self.1.value.load(Relaxed)
    }
    fn word(&self, target: i32) -> u64 {
        ((target as u64) << 32) | (self.0 as u64 + 1)
    }
    pub(super) fn publish(self, fd: i32, target: i32) {
        if let Some(cell) = FDS.get(fd as usize) {
            let old = cell.binding.swap(self.word(target), AcqRel);
            core::mem::forget(self);
            release(old);
        }
    }
    pub(super) fn get(fd: i32) -> Option<(Self, i32)> {
        let cell = &FDS.get(fd as usize)?.binding;
        let word = cell.load(Acquire);
        let (i, s) = slot(word)?;
        s.refs
            .try_update(AcqRel, Acquire, |r| {
                (r > 0 && r < WRITING - 1).then(|| r + 1)
            })
            .ok()?;
        let pin = Self(i, s);
        // If the slot was recycled before the increment, only a descriptor
        // that actually owns the pinned instance can pass this check.
        (cell.load(Acquire) == word).then_some((pin, (word >> 32) as i32))
    }
}
#[allow(unsafe_code)]
impl Drop for Lease {
    fn drop(&mut self) {
        let p = self.program();
        if self.1.refs.fetch_sub(1, AcqRel) == 1 {
            unsafe { iter_release(p) }
        }
    }
}
fn slot(word: u64) -> Option<(usize, &'static Slot)> {
    let i = (word & (STAMP - 1)).checked_sub(1)? as usize;
    Some((i, SLOTS.get(i)?))
}
fn release(word: u64) {
    if let Some((i, s)) = slot(word) {
        drop(Lease(i, s));
    }
}
fn pin(fd: i32) -> Option<(Lease, i32)> {
    Lease::get(fd).filter(|(_, target)| *target != PROGRAM)
}
fn revision(fd: i32) -> u64 {
    FDS.get(fd as usize).map_or(0, |s| s.changes.load(Acquire))
}

// None means the copy is uncertain, Some(None) means no link to publish.
fn resolve(
    fd: i32,
    rev: u64,
    had_link: bool,
    same_file: impl Fn() -> Option<bool>,
) -> Option<Option<(Lease, i32)>> {
    // Retry only the snapshot. A writer interrupted by this call may
    // never finish until we return, and dup2/dup3 cannot be replayed.
    let mut snapshot = rev;
    for _ in 0..16 {
        if snapshot.is_multiple_of(REVISION) {
            let candidate = pin(fd);
            let plain = !had_link && candidate.is_none();
            if !plain && !same_file()? {
                // The writer's source may have changed before our snapshot.
                // A mismatch cannot establish that the old link was copied.
                return None;
            }
            if revision(fd) == snapshot {
                // Without a comparison, a later plain fd cannot identify the copy.
                return (!plain || snapshot == rev).then_some(candidate);
            }
        }
        core::hint::spin_loop();
        snapshot = revision(fd);
    }
    None
}

// Only dup and F_DUPFD allocate a private descriptor we can safely discard.
// A racing replacement can change the source between pinning and copying.
// Bound retries so an interrupted writer can never block its signal handler.
pub fn duplicate(
    fd: i32,
    dup: impl Fn() -> i32,
    close: impl Fn(i32),
    same_file: impl Fn(i32, i32) -> Option<bool>,
) -> i32 {
    let source = some_or_return!(FDS.get(fd as usize), dup());
    for _ in 0..128 {
        let before = source.changes.load(Acquire);
        let pending = before % REVISION;
        let incoming = (WRITER..2 * WRITER).contains(&pending).then(|| {
            let from = (pending - WRITER) as i32;
            (from, revision(from))
        });
        let mut owner = pin(fd);
        let to = dup();
        return_if!(to < 0, to);
        if pending >= 2 * WRITER || source.changes.load(Acquire) != before {
            close(to);
            continue;
        }
        // The kernel can install a replacement before dup3 returns (e.g.
        // while closing a lingering socket). Resolve the copy directly.
        if let Some((incoming, rev)) = incoming {
            let Some(resolved) =
                resolve(incoming, rev, owner.is_some(), || same_file(incoming, to))
            else {
                close(to);
                continue;
            };
            owner = resolved;
        }
        if let Some((owner, target)) = owner {
            if to as usize >= MAX {
                close(to);
                return -28;
            }
            owner.publish(to, target);
        }
        return to;
    }
    // Contention can leave even a plain host fd without a stable revision.
    dup()
}

pub fn replace(
    fd: i32,
    to: i32,
    dup: impl FnOnce() -> i32,
    same_file: impl Fn() -> Option<bool>,
) -> i32 {
    return_if!(fd < 0, dup());
    let before = revision(fd);
    let mut pin = pin(fd);
    let Some(Descriptor { binding, changes }) = FDS.get(to as usize) else {
        return if pin.is_some() { -9 } else { dup() };
    };
    // Even a plain replacement may overlap the first link on this descriptor.
    let writer = WRITER + (fd as u64).min(WRITER);
    let start = changes.fetch_add(writer, AcqRel);
    let rc = dup();
    if rc >= 0 {
        // Overlapping calls can return in the opposite order to the kernel
        // replacements. Only publish the file that actually won.
        for _ in 0..128 {
            let current = changes.load(Acquire);
            let old = binding.load(Acquire);
            let matched = if start % REVISION != 0 || current != start + writer {
                same_file()
            } else {
                Some(true)
            };
            let rev = revision(fd);
            let changed = !before.is_multiple_of(REVISION) || rev != before;
            if matched == Some(false) && !changed {
                // Only a stable source proves another replacement won.
                break;
            }
            if matched != Some(true) {
                pin = None;
            } else if changed {
                // The source may have changed several times. Only a fresh
                // pin confirmed against the actual copy can be published.
                pin = resolve(fd, rev, false, &same_file).flatten();
            }
            let new = pin
                .as_ref()
                .map_or(0, |(owner, target)| owner.word(*target));
            let new = new | (old.wrapping_add(STAMP) & STAMP_MASK);
            if changes.load(Acquire) != current {
                continue;
            }
            if binding.compare_exchange(old, new, AcqRel, Acquire).is_ok() {
                core::mem::forget(pin);
                release(old);
                break;
            }
        }
    }
    changes.fetch_add(REVISION - writer, Release);
    rc
}

pub fn close(fd: i32) {
    if let Some(Descriptor { binding, changes }) = FDS.get(fd as usize) {
        if binding.load(Acquire) != 0 || changes.load(Acquire) % REVISION != 0 {
            // Invalidate source pins on close/reuse as well as pending writers.
            let old = binding.swap(0, AcqRel);
            changes.fetch_add(REVISION, Release);
            release(old);
        }
    }
}
