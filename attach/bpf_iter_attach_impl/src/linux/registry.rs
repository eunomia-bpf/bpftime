// SPDX-License-Identifier: MIT
//! A descriptor is one atomic (program slot + signed target). Only owned
//! references cross the descriptor lookup. Slots never move, even after close.
use super::*;
use core::{cell::UnsafeCell, sync::atomic::AtomicU32};
pub(super) const PROGRAM: i32 = i32::MIN;
const MAX: usize = 1 << 20; // MAX_MAX_FD_COUNT
const WRITING: u32 = u32::MAX;
struct Slot {
    refs: AtomicU32,
    value: UnsafeCell<(*mut ProgState, Layout)>,
}
// Only the writer with the exclusive WRITING claim may change value.
// A positive reference count keeps the compiled program immutable.
unsafe impl Sync for Slot {}
static SLOTS: [Slot; MAX] = [const {
    Slot {
        refs: AtomicU32::new(0),
        value: UnsafeCell::new((null_mut(), Layout::EMPTY)),
    }
}; MAX];
static FDS: [AtomicU64; MAX] = [const { AtomicU64::new(0) }; MAX];

pub(super) struct Lease(usize, &'static Slot);
impl Lease {
    pub(super) fn new(p: *mut ProgState, l: Layout) -> Option<Self> {
        let (i, s) = SLOTS.iter().enumerate().find(|(_, s)| {
            s.refs
                .compare_exchange(0, WRITING, Acquire, Relaxed)
                .is_ok()
        })?;
        unsafe { *s.value.get() = (p, l) }
        s.refs.store(1, Release);
        Some(Self(i, s))
    }
    pub(super) fn program(&self) -> (*mut ProgState, Layout) {
        unsafe { *self.1.value.get() }
    }
    pub(super) fn publish(self, fd: i32, target: i32) {
        if let Some(cell) = FDS.get(fd as usize) {
            let word = ((target as u64) << 32) | (self.0 as u64 + 1);
            let old = cell.swap(word, AcqRel);
            core::mem::forget(self);
            release(old);
        }
    }
    pub(super) fn get(fd: i32) -> Option<(Self, i32)> {
        let cell = FDS.get(fd as usize)?;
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
impl Drop for Lease {
    fn drop(&mut self) {
        let p = self.program().0;
        if self.1.refs.fetch_sub(1, AcqRel) == 1 {
            unsafe { iter_release(p) }
        }
    }
}
fn slot(word: u64) -> Option<(usize, &'static Slot)> {
    let i = (word as u32).checked_sub(1)? as usize;
    Some((i, SLOTS.get(i)?))
}
fn release(word: u64) {
    if let Some((i, s)) = slot(word) {
        drop(Lease(i, s));
    }
}
pub fn close(fd: i32) {
    if let Some(cell) = FDS.get(fd as usize) {
        if cell.load(Acquire) != 0 {
            release(cell.swap(0, AcqRel));
        }
    }
}
