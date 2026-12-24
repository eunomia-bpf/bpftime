// SPDX-License-Identifier: MIT
use super::{arch, Code};
use core::{cell::Cell, ptr::NonNull, sync::atomic::AtomicBool};

#[derive(Clone, Copy)]
pub struct Frame {
    // Code records outlive detach. A null site denotes an unused, zeroed frame.
    pub site: Option<&'static Code>,
    pub ret: u64,
    pub sp: u64,
}

// Shared only with nested traps on the owning thread. Helpers may run
// while a callback is live, so updates never borrow the whole state mutably.
pub(super) struct Slot {
    pub owned: AtomicBool,
    stack: [Cell<Frame>; 128],
    pub pending: Cell<usize>,
    pub regs: Cell<Option<NonNull<(arch::Regs, bool)>>>,
}

impl Slot {
    pub fn watch(&self, code: &'static Code, sp: u64, ra: &mut u64) {
        let pending = self.pending.get();
        if let Some(slot) = self.stack.get(pending) {
            let site = Some(code);
            slot.set(Frame { site, ret: *ra, sp });
            self.pending.set(pending + 1);
            *ra = super::signal::trampoline as *const () as u64;
        }
    }

    pub(crate) fn pop(&self, sp: u64) -> Option<Frame> {
        let stack = self.stack.get(..self.pending.get())?;
        let index = stack.iter().rposition(|f| f.get().sp.wrapping_add(8) >= sp);
        self.pending.set(index.unwrap_or(0));
        Some(stack[index?].get())
    }
}
