// SPDX-License-Identifier: MIT
//! Each atomic binding holds a slot and signed target. Only owned
//! references cross the descriptor lookup. Slots never move, even after close.
use super::*;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize};
pub(super) const PROGRAM: i32 = i32::MIN;
const MAX: usize = 1 << 20; // MAX_MAX_FD_COUNT
const WRITING: u32 = u32::MAX;
const RETIRED: u32 = WRITING - 1;
struct Slot {
    refs: AtomicU32,
    value: AtomicPtr<ProgState>,
    // A link owns a program binding (including its selector) until its last copy closes.
    owner: AtomicU64,
    dev: AtomicU64,
    ino: AtomicU64,
}
static SLOTS: [Slot; MAX] = [const {
    Slot {
        refs: AtomicU32::new(0),
        value: AtomicPtr::new(null_mut()),
        owner: AtomicU64::new(0),
        dev: AtomicU64::new(0),
        ino: AtomicU64::new(0),
    }
}; MAX];
// Only the retirement sweep needs the high-water mark.
static USED_SLOTS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_COPIES: AtomicU32 = AtomicU32::new(0);
static RETIRED_SLOTS: AtomicU32 = AtomicU32::new(0);

// A copy can discover its actual source only after the kernel has installed
// the destination. Even an empty registry can gain and lose its first link
// during the syscall. Keep unreferenced slots recoverable through publication.
struct CopyGuard;
impl CopyGuard {
    fn enter() -> Self {
        ACTIVE_COPIES.fetch_add(1, SeqCst);
        Self
    }
}
impl Drop for CopyGuard {
    fn drop(&mut self) {
        if ACTIVE_COPIES.fetch_sub(1, SeqCst) != 1 || RETIRED_SLOTS.load(Acquire) == 0 {
            return;
        }
        for (i, s) in SLOTS[..USED_SLOTS.load(Acquire)].iter().enumerate() {
            if s.refs.load(Acquire) != RETIRED {
                continue;
            }
            if ACTIVE_COPIES.load(SeqCst) != 0 {
                break;
            }
            if s.revive() {
                drop(Lease(i, s));
            }
        }
    }
}

impl Slot {
    fn matches(&self, [dev, ino]: [u64; 2]) -> bool {
        self.ino.load(Relaxed) == ino && self.dev.load(Relaxed) == dev
    }

    // Take a temporary reference before checking for new copies in Lease::drop.
    // A direct RETIRED -> WRITING could reclaim a later retirement of this slot.
    fn revive(&self) -> bool {
        if self
            .refs
            .compare_exchange(RETIRED, 1, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        RETIRED_SLOTS.fetch_sub(1, Release);
        true
    }
}

// Low bits count active replacements. Each completion advances the revision.
const REVISION: u64 = 1 << 32;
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
        Self::allocate(p, 0, [0, 0])
    }
    pub(super) fn link(self, fd: i32, target: i32) -> i32 {
        let id = some_or_return!(identity(fd), -9);
        let link = some_or_return!(Self::allocate(self.program(), self.word(target), id), -28);
        core::mem::forget(self);
        link.publish(fd, target);
        fd
    }
    fn allocate(p: *mut ProgState, owner: u64, [dev, ino]: [u64; 2]) -> Option<Self> {
        let (i, s) = SLOTS.iter().enumerate().find(|(_, s)| {
            s.refs
                .compare_exchange(0, WRITING, Acquire, Relaxed)
                .is_ok()
        })?;
        s.value.store(p, Relaxed);
        s.owner.store(owner, Relaxed);
        s.dev.store(dev, Relaxed);
        s.ino.store(ino, Relaxed);
        s.refs.store(1, Release);
        USED_SLOTS.fetch_max(i + 1, Release);
        Some(Self(i, s))
    }
    #[cfg(test)]
    pub(super) fn refs(&self) -> u32 {
        self.1.refs.load(Acquire)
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
    fn acquire(i: usize, s: &'static Slot) -> Option<Self> {
        let old = s
            .refs
            .try_update(AcqRel, Acquire, |r| match r {
                RETIRED => Some(1),
                r if r > 0 && r < RETIRED - 1 => Some(r + 1),
                _ => None,
            })
            .ok()?;
        if old == RETIRED {
            RETIRED_SLOTS.fetch_sub(1, Release);
        }
        Some(Self(i, s))
    }
    pub(super) fn get(fd: i32) -> Option<(Self, i32)> {
        let cell = &FDS.get(fd as usize)?.binding;
        let word = cell.load(Acquire);
        let (i, s) = slot(word)?;
        let pin = Self::acquire(i, s)?;
        // If the slot was recycled before the increment, only a descriptor
        // that actually owns the pinned instance can pass this check.
        (cell.load(Acquire) == word).then_some((pin, (word >> 32) as i32))
    }
}
#[allow(unsafe_code)]
impl Drop for Lease {
    fn drop(&mut self) {
        let s = self.1;
        loop {
            let refs = s.refs.load(Acquire);
            let next = if refs > 1 {
                refs - 1
            } else if ACTIVE_COPIES.load(SeqCst) == 0 {
                WRITING
            } else {
                // Count before publication so a racing revival cannot underflow.
                RETIRED_SLOTS.fetch_add(1, Release);
                RETIRED
            };
            if s.refs
                .compare_exchange(refs, next, AcqRel, Acquire)
                .is_err()
            {
                if next == RETIRED {
                    RETIRED_SLOTS.fetch_sub(1, Release);
                }
                continue;
            }
            if next == RETIRED {
                // Pair with the last guard even if its scan already passed us.
                if ACTIVE_COPIES.fetch_add(0, SeqCst) == 0 && s.revive() {
                    continue;
                }
            } else if next == WRITING {
                s.dev.store(0, Relaxed);
                s.ino.store(0, Relaxed);
                let owner = s.owner.load(Relaxed);
                if owner == 0 {
                    unsafe { iter_release(self.program()) }
                } else {
                    release(owner)
                }
                s.refs.store(0, Release);
            }
            break;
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

fn identity(fd: i32) -> Option<[u64; 2]> {
    let [dev, ino, ..] = linux::stat(fd, c"")?;
    Some([dev, ino])
}

// The source may have changed twice around the copy. Only the destination
// tells us which link the kernel actually installed.
fn copied(
    fd: i32,
    to: i32,
    original: Option<(Lease, i32)>,
    same_file: impl Fn() -> Option<bool>,
) -> Option<(Lease, i32)> {
    let id = identity(to)?;
    if original
        .as_ref()
        .is_some_and(|(lease, _)| lease.1.matches(id))
    {
        return original;
    }
    // A fresh pin may avoid a scan. Bindings without a recorded identity
    // still need an alias check bracketed by a stable source revision.
    for _ in 0..16 {
        let snapshot = revision(fd);
        if !snapshot.is_multiple_of(REVISION) {
            break;
        }
        let Some((lease, target)) = pin(fd) else {
            break;
        };
        if lease.1.matches(id) {
            return Some((lease, target));
        }
        if lease.1.owner.load(Relaxed) != 0 || same_file() != Some(true) {
            break;
        }
        if revision(fd) == snapshot {
            return Some((lease, target));
        }
    }
    SLOTS.iter().enumerate().find_map(|(i, s)| {
        if !s.matches(id) {
            return None;
        }
        let lease = Lease::acquire(i, s)?;
        // The slot could have been recycled between lookup and acquisition.
        let owner = s.owner.load(Relaxed);
        (owner != 0 && s.matches(id)).then_some((lease, (owner >> 32) as i32))
    })
}

pub fn duplicate(
    fd: i32,
    dup: impl Fn() -> i32,
    close: impl Fn(i32),
    same_file: impl Fn(i32, i32) -> Option<bool>,
) -> i32 {
    let _copy = CopyGuard::enter();
    let before = revision(fd);
    let mut owner = pin(fd);
    let to = dup();
    return_if!(to < 0, to);
    if !before.is_multiple_of(REVISION) || revision(fd) != before {
        owner = copied(fd, to, owner, || same_file(fd, to));
    }
    if let Some((owner, target)) = owner {
        if to as usize >= MAX {
            close(to);
            return -28;
        }
        owner.publish(to, target);
    }
    to
}

pub fn replace(
    fd: i32,
    to: i32,
    dup: impl FnOnce() -> i32,
    same_file: impl Fn() -> Option<bool>,
) -> i32 {
    let _copy = CopyGuard::enter();
    return_if!(fd < 0, dup());
    let before = revision(fd);
    let mut pin = pin(fd);
    let Some(Descriptor { binding, changes }) = FDS.get(to as usize) else {
        return if pin.is_some() { -9 } else { dup() };
    };
    // Even a plain replacement may overlap the first link on this descriptor.
    let start = changes.fetch_add(1, AcqRel);
    let initial_to = binding.load(Acquire);
    let rc = dup();
    if rc >= 0 {
        // Overlapping calls can return in the opposite order to the kernel
        // replacements. Only publish the file that actually won.
        for _ in 0..128 {
            let current = changes.load(Acquire);
            let old = binding.load(Acquire);
            let dst_changed = !start.is_multiple_of(REVISION) || current != start.wrapping_add(1);
            let src_changed = !before.is_multiple_of(REVISION) || revision(fd) != before;
            if dst_changed {
                let new_program = old != initial_to && (old >> 32) as i32 == PROGRAM;
                let matched = (!src_changed || new_program).then(&same_file).flatten();
                // A mismatch proves another writer won only while fd stays stable.
                if !src_changed && matched == Some(false) && revision(fd) == before {
                    break;
                }
                // Programs share /dev/null, so copied() cannot recover a new one.
                if matched != Some(true) && new_program {
                    break;
                }
            }
            if dst_changed || src_changed {
                pin = copied(fd, to, pin, &same_file);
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
    changes.fetch_add(REVISION - 1, Release);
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
