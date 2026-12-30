// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure return-stack pool and trap dispatch for trap uprobes/uretprobes.
use super::*;
use core::cell::Cell;

// Code records outlive detach. A null site denotes an unused, zeroed frame.
pub(crate) type Frame = (Option<&'static Code>, u64, u64);

// Shared only with nested traps on the owning thread. Helpers may run while a
// callback is live, so updates never borrow the whole state mutably.
pub(crate) struct Slot {
    pub owned: AtomicBool,
    stack: [Cell<Frame>; 128],
    pending: Cell<usize>,
}

impl Slot {
    pub(crate) const fn new() -> Self {
        Self {
            owned: AtomicBool::new(false),
            stack: [const { Cell::new((None, 0, 0)) }; 128],
            pending: Cell::new(0),
        }
    }

    fn pop(&self, sp: u64) -> Option<Frame> {
        let stack = self.stack.get(..self.pending.get())?;
        let i = stack.iter().rposition(|f| f.get().2.wrapping_add(8) >= sp);
        self.pending.set(i.unwrap_or(0));
        Some(stack[i?].get())
    }
}

// The initial-exec slot is one nullable pointer. Nested signals may access
// it too, so never borrow its contents exclusively.
pub(crate) type Tls = Cell<Option<&'static Slot>>;

pub(crate) fn claim(tls: &Tls) -> Option<&'static Slot> {
    return_if!(tls.get().is_some(), tls.get());
    let free = |s: &&Slot| {
        s.owned
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_ok()
    };
    let s = signal::SLOTS.0.iter().find(free);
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

pub(crate) fn reset_slots(current: Option<&'static Slot>) {
    // The owner vanished at fork. Reinitialize before allowing reuse.
    for s in &signal::SLOTS.0 {
        if current.is_none_or(|c| !core::ptr::eq(c, s)) {
            s.pending.set(0);
            s.owned.store(false, Release);
        }
    }
}

fn invoke(code: &'static Code, r: &arch::Gprs, kind: i32) -> (bool, Option<u64>) {
    let calls = some_or_return!(code.calls(), (false, None));
    let snap = (arch::snapshot(*r), kind == RETURN);
    calls.invoke_scoped(&snap, |s| s.0, kind, code.addr, true)
}

pub(crate) fn dispatch(
    tls: &Tls,
    r: &mut arch::Gprs,
    outer: bool,
    ra: impl FnOnce(&mut arch::Gprs) -> Option<&mut u64>,
) -> bool {
    // INT3 reports the following byte. Other architectures report the trap.
    let pc = (r[arch::PC] as usize).wrapping_sub(usize::from(cfg!(target_arch = "x86_64")));
    if pc == signal::trampoline as Ptr as usize {
        let (site, ret, _) = some_or_return!(tls.get().and_then(|s| s.pop(r[arch::SP])), false);
        r[arch::PC] = ret;
        // Resume the saved site directly. A detached site has no calls,
        // even if the same address now holds different instructions.
        if let Some(cb) = site.filter(|_| outer) {
            invoke(cb, r, RETURN);
        }
        return true;
    }
    let code = some_or_return!(code_for(pc), false);
    if code.addr != pc {
        r[arch::PC] = (code.addr + code.insn.len) as u64;
        return true;
    }
    // The callback sees the entry PC. An override installs the caller's PC.
    r[arch::PC] = pc as u64;
    if let Some(s) = outer.then(|| claim(tls)).flatten() {
        let (watch, val) = invoke(code, r, ENTRY);
        let sp = r[arch::SP];
        if let Some(ra) = (watch || val.is_some()).then(|| ra(r)).flatten() {
            let n = s.pending.get();
            if let Some(slot) = watch.then(|| s.stack.get(n)).flatten() {
                slot.set((Some(code), *ra, sp));
                s.pending.set(n + 1);
                *ra = signal::trampoline as Ptr as u64;
            }
            if let (ret, Some(v)) = (*ra, val) {
                (r[arch::PC], r[arch::RESULT]) = (ret, v);
                r[arch::SP] += u64::from(cfg!(target_arch = "x86_64")) * 8;
                return true;
            }
        }
    }
    if let Some(slot) = &code.slot {
        r[arch::PC] = slot.as_ptr() as u64;
    } else {
        #[cfg(target_arch = "riscv64")]
        arch::emulate(r, code.insn, pc);
    }
    true
}
