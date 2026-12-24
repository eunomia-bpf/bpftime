//! Shared reservation operations for the fixed TLS return stack.
pub const CAPACITY: usize = 22;

pub fn reserve_step(index: usize) -> Option<usize> {
    if index < CAPACITY {
        Some(index + 1)
    } else {
        None
    }
}

/// A failed compare-exchange retries with the newly observed depth.
pub fn release_step(depth: usize) -> Option<usize> {
    if depth == 0 || depth > CAPACITY {
        None
    } else {
        Some(depth - 1)
    }
}

pub const TLS_SIZE: usize = 592;
pub const SAVE_GUARD: usize = 236;
pub const PREVIOUS: usize = 224;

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

pub enum Peek {
    Skip,
    Stop,
    Frame(Record),
}

/// Ownership predicate unifying TLS-carrier and stack-frame return probes.
/// Stack-frame probes leave callee-saved carrier registers untouched and own a
/// frame only on matching return SP; any entry at `saved <= current` prunes it.
#[inline(always)]
pub fn owns_frame(
    stack_frame: bool,
    returning: bool,
    saved: usize,
    current: usize,
    tls_owns: bool,
) -> bool {
    if stack_frame {
        returning && saved == current
    } else {
        tls_owns
    }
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
    indices: [u16; CAPACITY],
    pub saving: u8,
    pub previous: [usize; CAPACITY],
    stack: [usize; CAPACITY],
}

pub struct Record {
    pub site: u16,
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
        site: u16,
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
    pub fn peek_top(&self, depth: usize) -> Option<(u16, usize)> {
        if depth == 0 || depth > CAPACITY {
            return None;
        }
        let i = depth - 1;
        Some((self.indices[i], self.stack[i]))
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

    /// Inspect pending frame `index` below `limit` if its saved SP satisfies
    /// the caller's bound: at least `min_sp` before a match, or equal to the
    /// matched frame's SP when following chained tail calls.
    #[inline(always)]
    pub fn peek(
        &self,
        index: usize,
        limit: usize,
        min_sp: usize,
        matched_sp: Option<usize>,
    ) -> Peek {
        if index >= limit || limit > CAPACITY {
            return Peek::Stop;
        }
        let sp = self.stack[index];
        match matched_sp {
            Some(exact) => {
                if sp != exact {
                    return Peek::Stop;
                }
            }
            None => {
                if sp < min_sp {
                    return Peek::Skip;
                }
            }
        }
        Peek::Frame(Record {
            site: self.indices[index],
            pc: self.returns[index],
            carrier: self.previous[index],
            sp,
        })
    }
}

/// Sentinel `Tls::guard` value held exclusively during `entry`/`replace` callbacks.
/// `0` means idle, `1` means dispatcher bookkeeping (not in a callback), and any
/// value in `2..ENTRY_GUARD` holds the saved caller PC during a `leave` callback.
pub const ENTRY_GUARD: usize = usize::MAX;

/// Count of outer pending return frames visible from an active callback.
/// Returns 0 when idle (`guard == 0`), during dispatcher bookkeeping (`guard == 1`),
/// or for invalid depths. Exposes `depth` during `entry`/`replace` (`ENTRY_GUARD`)
/// and `depth - 1` during `leave` (`2 <= guard < ENTRY_GUARD`).
#[inline(always)]
pub fn pending_depth(guard: usize, depth: usize) -> usize {
    if guard <= 1 || depth == 0 || depth > CAPACITY {
        0
    } else if guard == ENTRY_GUARD {
        depth
    } else {
        depth - 1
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
