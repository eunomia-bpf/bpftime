// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{arch, os, Entry};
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

// Lives in the thread's existing signal slot, separate from pending returns.
pub(super) struct ActiveStack {
    frames: [AtomicPtr<Entry>; ACTIVE_DEPTH],
    depth: AtomicUsize,
}

impl ActiveStack {
    pub const fn new() -> Self {
        Self {
            frames: [const { AtomicPtr::new(core::ptr::null_mut()) }; ACTIVE_DEPTH],
            depth: AtomicUsize::new(0),
        }
    }

    pub fn enter(&self, entry: &Entry) -> bool {
        let depth = self.depth.load(Relaxed) & !RESET;
        let Some(frame) = self.frames.get(depth) else {
            return false;
        };
        frame.store(core::ptr::from_ref(entry).cast_mut(), Relaxed);
        self.update(entry, depth + 1, 1);
        true
    }

    pub fn leave(&self, entry: &Entry) {
        let depth = self.depth.load(Relaxed) & !RESET;
        self.update(entry, depth - 1, -1);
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
    fn undo_interrupted(entry: &Entry, mut count: u64, delta: i64) {
        let generation = count / GENERATION;
        while count / GENERATION == generation {
            let corrected = count.wrapping_add_signed(-delta);
            match entry
                .active
                .compare_exchange(count, corrected, SeqCst, Relaxed)
            {
                Ok(_) => return,
                Err(actual) => count = actual,
            }
        }
    }

    pub fn clear(&self) {
        self.depth.store(0, Relaxed);
        for frame in &self.frames {
            frame.store(core::ptr::null_mut(), Relaxed);
        }
    }
}

pub(super) extern "C" fn after_fork() {
    let stack = super::signal::reset_slots();
    let depth = stack.map_or(0, |s| s.depth.fetch_or(RESET, Relaxed) & !RESET);
    compiler_fence(Acquire);
    for entry in super::sites().flat_map(super::entries) {
        let old = entry.active.load(Relaxed);
        if old == 0 && depth == 0 {
            continue;
        }
        let count = stack.map_or(0, |s| {
            s.frames
                .iter()
                .take(depth)
                .filter(|f| core::ptr::eq(f.load(Relaxed), entry))
                .count()
        });
        let generation = old.wrapping_add(GENERATION) & !(GENERATION - 1);
        entry
            .active
            .store(generation | BIAS | count as u64, Relaxed);
    }
    WRITER.store(false, Release);
}

pub(super) struct Writer(());
impl Writer {
    pub fn try_lock() -> Option<Self> {
        for _ in 0..128 {
            if WRITER
                .compare_exchange(false, true, Acquire, Relaxed)
                .is_ok()
            {
                return Some(Self(()));
            }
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
            if self.readers() == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        while self.readers() != 0 {
            if *yields == 0 {
                return false;
            }
            *yields -= 1;
            os::yield_now();
        }
        true
    }
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub function: usize,
    pub ret: u64,
    pub sp: u64,
}

pub struct State {
    stack: [Frame; MAX_DEPTH],
    pub depth: usize,
    pub regs: *const arch::Regs,
    pub returning: bool,
    pub replacement: Option<u64>,
}
impl State {
    pub const EMPTY: Self = Self {
        stack: [Frame {
            function: 0,
            ret: 0,
            sp: 0,
        }; MAX_DEPTH],
        depth: 0,
        regs: core::ptr::null(),
        returning: false,
        replacement: None,
    };

    pub fn push(&mut self, frame: Frame) -> bool {
        let Some(slot) = self.stack.get_mut(self.depth) else {
            return false;
        };
        *slot = frame;
        self.depth += 1;
        true
    }

    pub fn pop(&mut self, sp: u64) -> Option<Frame> {
        while self.depth > 0 {
            self.depth -= 1;
            let frame = *self.stack.get(self.depth)?;
            if frame.sp.wrapping_add(8) >= sp {
                return Some(frame);
            }
        }
        None
    }
}
