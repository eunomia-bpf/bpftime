// SPDX-License-Identifier: MIT
use super::{arch, entries, os, Entry, Site, OVERRIDE};
use bpftime_runtime::return_if;
use core::cell::Cell;
use core::ptr::{from_ref, null_mut, NonNull};
use core::sync::atomic::{compiler_fence, AtomicBool, AtomicPtr, AtomicUsize, Ordering::*};

// Only control operations serialize. Signal handlers never acquire this flag.
static WRITER: AtomicBool = AtomicBool::new(false);

const MAX_DEPTH: usize = 128;
const ACTIVE_DEPTH: usize = 16;
const RESET: usize = 1 << 31;
// Leave room for an interrupted final decrement to borrow without
// changing the generation while another child reader enters.
const BIAS: u64 = 1 << 32;
const GENERATION: u64 = BIAS << 1;

#[derive(Clone, Copy)]
pub struct Frame {
    pub function: usize,
    pub ret: u64,
    pub sp: u64,
}

// Shared only with nested traps on the owning thread. Helpers may run
// while a callback is live, so updates never borrow the whole state mutably.
pub(super) struct Slot {
    pub owned: AtomicBool,
    frames: [AtomicPtr<Entry>; ACTIVE_DEPTH],
    depth: AtomicUsize,
    stack: [Cell<Frame>; MAX_DEPTH],
    pending: Cell<usize>,
    pub regs: Cell<Option<NonNull<arch::Regs>>>,
    pub returning: Cell<bool>,
    pub replacement: Cell<Option<u64>>,
}
pub(super) struct Reader<'a>(&'a Slot, pub &'a Entry);
impl Drop for Reader<'_> {
    fn drop(&mut self) {
        let depth = self.0.depth.load(Relaxed) & !RESET;
        self.0.update(self.1, depth - 1, -1);
    }
}

impl Slot {
    pub const fn new() -> Self {
        const EMPTY: Frame = Frame {
            function: 0,
            ret: 0,
            sp: 0,
        };
        Self {
            owned: AtomicBool::new(false),
            frames: [const { AtomicPtr::new(null_mut()) }; ACTIVE_DEPTH],
            depth: AtomicUsize::new(0),
            stack: [const { Cell::new(EMPTY) }; MAX_DEPTH],
            pending: Cell::new(0),
            regs: Cell::new(None),
            returning: Cell::new(false),
            replacement: Cell::new(None),
        }
    }

    pub fn idle(&self) -> bool {
        self.regs.get().is_none() && self.pending.get() == 0
    }

    pub fn reset(&self) {
        self.pending.set(0);
        self.regs.set(None);
        self.replacement.set(None);
        self.returning.set(false);
        self.depth.store(0, Relaxed);
        for frame in &self.frames {
            frame.store(null_mut(), Relaxed);
        }
        self.owned.store(false, Release);
    }

    pub fn watch(&self, function: usize, sp: u64, ra: &mut u64) {
        let pending = self.pending.get();
        if let Some(slot) = self.stack.get(pending) {
            let ret = *ra;
            slot.set(Frame { function, ret, sp });
            self.pending.set(pending + 1);
            *ra = super::signal::TRAMPOLINE.load(Acquire) as u64;
        }
    }

    pub fn pop(&self, sp: u64) -> Option<Frame> {
        while let Some(pending) = self.pending.get().checked_sub(1) {
            self.pending.set(pending);
            let frame = self.stack.get(pending)?.get();
            return_if!(frame.sp.wrapping_add(8) >= sp, Some(frame));
        }
        None
    }

    pub fn enter<'a>(&'a self, entry: &'a Entry) -> Option<Reader<'a>> {
        let depth = self.depth.load(Relaxed) & !RESET;
        let frame = self.frames.get(depth)?;
        frame.store(from_ref(entry).cast_mut(), Relaxed);
        self.update(entry, depth + 1, 1);
        Some(Reader(self, entry))
    }

    fn update(&self, entry: &Entry, depth: usize, delta: i64) {
        // Only the owner writes the stack. Publish the frame before a signal
        // can observe its depth, then update the shared reader count once.
        compiler_fence(Release);
        self.depth.store(depth, Relaxed);
        compiler_fence(SeqCst);
        let generation = entry.active.load(Relaxed) / GENERATION;
        compiler_fence(Acquire);
        if self.depth.load(Relaxed) & RESET == 0 {
            let old = entry.active.fetch_add(delta as u64, SeqCst);
            // A signal may fork between the reset check and the addition.
            // The child already counted this frame change from the stack.
            if old / GENERATION != generation {
                Self::undo_interrupted(entry, old.wrapping_add_signed(delta), delta);
            }
        }
    }

    // Only reached in a child interrupted between the check and the add.
    // A further fork rebuilds the count again, superseding this correction.
    #[cold]
    #[inline(never)]
    fn undo_interrupted(entry: &Entry, count: u64, delta: i64) {
        let generation = count / GENERATION;
        let _ = entry.active.try_update(SeqCst, Relaxed, |actual| {
            (actual / GENERATION == generation).then(|| actual.wrapping_add_signed(-delta))
        });
    }
}

pub(super) extern "C" fn after_fork() {
    let stack = super::signal::reset_slots();
    let depth = stack.map_or(0, |s| s.depth.fetch_or(RESET, Relaxed) & !RESET);
    compiler_fence(Acquire);
    let frames = stack.into_iter().flat_map(|s| &s.frames).take(depth);
    for entry in super::sites().flat_map(entries) {
        let old = entry.active.load(Relaxed);
        if old == 0 && depth == 0 {
            continue;
        }
        let count = frames
            .clone()
            .filter(|f| core::ptr::eq(f.load(Relaxed), entry))
            .count();
        let generation = old.wrapping_add(GENERATION) & !(GENERATION - 1);
        let active = generation | BIAS | count as u64;
        entry.active.store(active, Relaxed);
    }
    WRITER.store(false, Release);
}

pub(super) struct Writer(());
impl Writer {
    pub fn try_lock() -> Option<Self> {
        for _ in 0..128 {
            let locked = WRITER.compare_exchange(false, true, Acquire, Relaxed);
            return_if!(locked.is_ok(), Some(Self(())));
            os::yield_now();
        }
        None
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        WRITER.store(false, Release);
    }
}

impl Site {
    pub(super) fn targets(&self, owner: usize, id: i32) -> impl Iterator<Item = &'static Entry> {
        entries(self).filter(move |e| e.owner == owner && (id == 0 || e.id == id))
    }

    pub(super) fn tail(&self, kind: i32) -> Result<&AtomicPtr<Entry>, i32> {
        entries(self).try_fold(&self.first, |_, e| {
            let exclusive = kind >= OVERRIDE || e.kind >= OVERRIDE;
            return_if!(e.enabled.load(Relaxed) && exclusive, Err(-os::EEXIST));
            Ok(&e.next)
        })
    }

    // Concurrent attaches may have reused the owner or id. Unlink by identity.
    pub(super) fn unlink(&self, batch: &[&Entry]) {
        let mut link = &self.first;
        for e in entries(self) {
            if batch.iter().any(|old| core::ptr::eq(*old, e)) {
                link.store(e.next.load(Acquire), Release);
            } else {
                link = &e.next;
            }
        }
    }
}

impl Entry {
    pub(super) fn readers(&self) -> u32 {
        self.active.load(SeqCst) as u32
    }

    pub(super) fn disable(&self) {
        // Pairs with increment-before-test in the signal path.
        self.enabled.store(false, SeqCst);
    }

    pub(super) fn quiesce(&self, yields: &mut usize) -> bool {
        for _ in 0..64 {
            return_if!(self.readers() == 0, true);
            core::hint::spin_loop();
        }
        while self.readers() != 0 {
            return_if!(*yields == 0, false);
            *yields -= 1;
            os::yield_now();
        }
        true
    }
}
