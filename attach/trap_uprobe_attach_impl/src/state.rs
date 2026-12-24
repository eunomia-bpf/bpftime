// SPDX-License-Identifier: MIT
use super::arch;
use bpftime_runtime::return_if;
use core::{
    cell::Cell,
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering::*},
};
const MAX_DEPTH: usize = 128;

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
    stack: [Cell<Frame>; MAX_DEPTH],
    pending: Cell<usize>,
    pub regs: Cell<Option<NonNull<arch::Regs>>>,
    pub returning: Cell<bool>,
}
impl Slot {
    pub fn idle(&self) -> bool {
        self.regs.get().is_none() && self.pending.get() == 0
    }

    pub fn reset(&self) {
        self.pending.set(0);
        self.regs.set(None);
        self.returning.set(false);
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
}
