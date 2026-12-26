// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure return-stack pool for trap uretprobes.
use super::*;
use core::{cell::Cell, ptr::NonNull};

#[derive(Clone, Copy)]
pub(crate) struct Frame(pub Option<&'static Code>, pub u64, pub u64);

// Shared only with nested traps on the owning thread. Helpers may run while a
// callback is live, so updates never borrow the whole state mutably.
pub(crate) struct Slot {
    pub owned: AtomicBool,
    stack: [Cell<Frame>; 128],
    pending: Cell<usize>,
    pub regs: Cell<Option<NonNull<(arch::Regs, bool)>>>,
}

impl Slot {
    pub(crate) const fn new() -> Self {
        Self {
            owned: AtomicBool::new(false),
            stack: [const { Cell::new(Frame(None, 0, 0)) }; 128],
            pending: Cell::new(0),
            regs: Cell::new(None),
        }
    }

    pub(crate) fn watch(&self, code: &'static Code, sp: u64, ra: &mut u64, tramp: u64) {
        if let Some(slot) = self.stack.get(self.pending.get()) {
            slot.set(Frame(Some(code), *ra, sp));
            self.pending.set(self.pending.get() + 1);
            *ra = tramp;
        }
    }

    pub(crate) fn pop(&self, sp: u64) -> Option<Frame> {
        let stack = self.stack.get(..self.pending.get())?;
        let i = stack.iter().rposition(|f| f.get().2.wrapping_add(8) >= sp);
        self.pending.set(i.unwrap_or(0));
        Some(stack[i?].get())
    }
}

pub(crate) type Tls = Cell<Option<&'static Slot>>;

pub(crate) fn claim(slots: &'static [Slot], tls: &Tls) -> Option<&'static Slot> {
    return_if!(tls.get().is_some(), tls.get());
    let take = |s: &&Slot| {
        s.owned
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_ok()
    };
    let s = slots.iter().find(take);
    #[cfg(test)]
    if s.is_none() {
        EXHAUSTED.fetch_add(1, Relaxed);
    }
    tls.set(s);
    s
}

pub(crate) fn release(tls: &Tls) {
    if let Some(s) = tls.get().filter(|s| s.pending.get() == 0) {
        tls.set(None);
        s.owned.store(false, Release);
    }
}

pub(crate) fn reset_slots(slots: &[Slot], current: Option<&'static Slot>) {
    for s in slots
        .iter()
        .filter(|s| current.is_none_or(|c| !core::ptr::eq(c, *s)))
    {
        s.pending.set(0);
        s.regs.set(None);
        s.owned.store(false, Release);
    }
}
