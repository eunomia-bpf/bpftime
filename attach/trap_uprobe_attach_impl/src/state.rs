// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{arch, os, Entry};
use core::sync::atomic::{AtomicBool, Ordering::*};

// Only control operations serialize. Signal handlers never acquire this flag.
static WRITER: AtomicBool = AtomicBool::new(false);
pub(super) struct Writer(());
impl Writer {
    pub fn try_lock() -> Option<Self> {
        // A fork can leave the writer held by a thread absent in the child.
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
    pub(super) fn disable(&self) {
        // Pairs with increment-before-test in the signal path.
        self.enabled.store(false, SeqCst);
    }

    pub(super) fn quiesce(&self, yields: &mut usize) -> bool {
        for _ in 0..64 {
            if self.active.load(SeqCst) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        while self.active.load(SeqCst) != 0 {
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
    stack: [Frame; 128],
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
        }; 128],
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
