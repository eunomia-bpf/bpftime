//! Shared reservation operations for the fixed TLS return stack.
use core::sync::atomic::{AtomicUsize, Ordering};
pub const CAPACITY: usize = 64;

pub fn reserve_next(index: usize) -> Option<usize> {
    if index < CAPACITY {
        Some(index + 1)
    } else {
        None
    }
}

/// Signals may interrupt between reservation and frame initialization. A nested
/// invocation reserves a higher index and returns before the interrupted store.
pub fn reserve(depth: &AtomicUsize) -> Option<usize> {
    // Never increment past capacity, even transiently during signal delivery.
    depth
        .try_update(Ordering::Relaxed, Ordering::Relaxed, reserve_next)
        .ok()
}

pub fn release(depth: &AtomicUsize) {
    depth.fetch_sub(1, Ordering::Relaxed);
}

pub const TLS_SIZE: usize = 1624;
pub const SAVE_GUARD: usize = 592;
pub const PREVIOUS: usize = 584;

/// Equal SP can also be a tail call, which inherits the installed return PC.
#[inline(always)]
pub fn bypassed(saved: usize, current: usize, tail: bool) -> bool {
    saved < current || saved == current && !tail
}

#[inline(always)]
pub fn enter(enabled: usize, guard: usize) -> bool {
    enabled == 1 && guard == 0
}

#[derive(Clone, Copy)]
pub enum Action {
    Keep,
    Prune,
    Return,
}

#[inline(always)]
pub fn action(saved: usize, current: usize, returning: bool, owns: bool) -> Action {
    if returning && owns {
        Action::Return
    } else if returning || bypassed(saved, current, owns) {
        Action::Prune
    } else {
        Action::Keep
    }
}

/// The dispatcher holds its thread guard for the entire borrow. The assembly
/// save guard occupies the byte just after the packed site indices.
#[repr(C)]
pub struct Frames {
    pub returns: [usize; CAPACITY],
    indices: [u8; CAPACITY],
    pub saving: u8,
    pub previous: [usize; CAPACITY],
    stack: [usize; CAPACITY],
}

pub struct Record {
    pub site: u8,
    pub sp: usize,
    pub pc: usize,
    pub carrier: usize,
}

impl Frames {
    /// Signal-frame CFI describes an exact instruction PC. Record the byte
    /// inside the call. Ordinary CFI instead expects the unadjusted PC.
    #[inline(always)]
    pub fn save(
        &mut self,
        index: usize,
        site: u8,
        sp: usize,
        pc: usize,
        carrier: usize,
        bias: usize,
    ) -> bool {
        if index >= CAPACITY {
            return false;
        }
        self.returns[index] = pc.wrapping_sub(bias);
        self.previous[index] = carrier;
        self.indices[index] = site;
        self.stack[index] = sp;
        true
    }

    #[inline(always)]
    pub fn top(
        &self,
        depth: usize,
        sp: usize,
        returning: bool,
        owns: bool,
    ) -> Option<(Record, bool)> {
        if depth == 0 || depth > CAPACITY {
            return None;
        }
        let i = depth - 1;
        let saved = self.stack[i];
        let resume = match action(saved, sp, returning, owns) {
            Action::Keep => return None,
            Action::Return => true,
            Action::Prune => false,
        };
        let record = Record {
            site: self.indices[i],
            pc: self.returns[i],
            carrier: self.previous[i],
            sp: saved,
        };
        Some((record, resume))
    }
}

/// Zero offset places the return on the boundary immediately after the
/// ordinary FDE. Otherwise the signal FDE needs the exact call-site PC.
pub fn bias(offset: usize) -> usize {
    if offset == 0 {
        0
    } else {
        1
    }
}
