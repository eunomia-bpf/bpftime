//! Retention is deliberate: a callback count never authorizes unmapping.
use super::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum State {
    Prepared,
    Enabled,
    Disabled,
    Reclaimed,
}

#[derive(Clone, Copy)]
pub enum Event {
    Publish,
    Disable,
    Enable,
    Reclaim { quiescent: bool, active: usize },
}

pub fn transition(s: State, e: Event) -> Result<State> {
    use {Event::*, State::*};
    match (s, e) {
        (Prepared, Publish) | (Disabled, Enable) | (Enabled, Enable) => Ok(Enabled),
        (Enabled | Disabled, Disable) => Ok(Disabled),
        (
            Disabled,
            Reclaim {
                quiescent: true,
                active: 0,
            },
        ) => Ok(Reclaimed),
        _ => Err(Error::Invalid),
    }
}

pub fn decode(value: usize) -> Result<State> {
    match value {
        0 => Ok(State::Prepared),
        1 => Ok(State::Enabled),
        2 => Ok(State::Disabled),
        3 => Ok(State::Reclaimed),
        _ => Err(Error::Invalid),
    }
}

pub const IH_QUIESCENT: u64 = 1;
pub const IH_LIVE: u64 = 2;
pub const IH_HOTPATCH: u64 = 4;
pub const IH_FAST_ABI: u64 = 8;
pub const IH_INT_ONLY: u64 = 16;
pub const IH_STACK_FRAME: u64 = 32;

/// Immutable decisions made before reserving any resources.
#[derive(Clone, Copy)]
pub struct Plan {
    pub live: bool,
    pub hotpatch: bool,
    pub quiescent_live: bool,
    pub stack_frame: bool,
    pub mode: u64,
    pub start: usize,
    pub window: usize,
    pub continuation: usize,
}

pub fn permitted(policy: u64, got: bool, arm: bool) -> bool {
    match policy {
        IH_QUIESCENT => !got,
        IH_LIVE => true,
        6 => !got && !arm,
        _ => false,
    }
}

pub fn plan(target: usize, flags: u64, got: bool, arm: bool) -> Result<Plan> {
    let mode = super::thunk::mode(flags)?;
    if !permitted(flags & 7, got, arm) {
        return Err(Error::Unsupported);
    }
    let hotpatch = flags & IH_HOTPATCH != 0;
    let pad = if hotpatch { 5 } else { 0 };
    let start = target.checked_sub(pad).ok_or(Error::Unsupported)?;
    Ok(Plan {
        hotpatch,
        quiescent_live: false,
        stack_frame: flags & IH_STACK_FRAME != 0,
        live: flags & IH_LIVE != 0,
        start,
        mode,
        window: if got { 1 } else { 32 + pad },
        continuation: if arm {
            64
        } else if mode == 0 {
            116
        } else {
            128
        },
    })
}

/// A failed permission restore can follow a visible store. Keep ownership
/// through the handle until a quiescent restore succeeds.
pub fn published(written: bool, restored: bool) -> Option<State> {
    if !written {
        None
    } else if restored {
        Some(State::Enabled)
    } else {
        Some(State::Disabled)
    }
}

pub fn toggle(
    value: usize,
    request: Option<Event>,
    active: usize,
) -> core::result::Result<State, i32> {
    let event = match request {
        Some(e) => e,
        None => Event::Reclaim {
            quiescent: true,
            active,
        },
    };
    let next = match decode(value) {
        Ok(current) => transition(current, event),
        Err(e) => Err(e),
    };
    match next {
        Ok(state) => Ok(state),
        Err(_) => match event {
            Event::Reclaim { .. } => Err(-16),
            _ => Err(-22),
        },
    }
}

/// Exclusive means a single thread or all siblings parked outside the window.
/// The writer must also mask asynchronous signal delivery.
pub fn live_quiescent(live: bool, exclusive: bool, signals_masked: bool) -> bool {
    !live || (exclusive && signals_masked)
}

/// A resumed thread must not execute any displaced instruction, including
/// the first one. The caller supplies the checked exclusive upper bound.
pub fn pc_disjoint(pc: usize, start: usize, end: usize) -> bool {
    pc < start || pc >= end
}

/// Counts bracket a fresh scan after the previous invitations acknowledged.
pub fn snapshot(parked: usize, used: usize, seen: usize, before: usize, after: usize) -> bool {
    parked == used && seen == parked && before == parked + 1 && after == before
}

/// A handler's acknowledgement precedes sigreturn. Only a subsequent
/// unmasked observation (or task death) permits recycling the slot.
pub fn drained(dead: bool, leaving: bool, unmasked: bool) -> bool {
    dead || (leaving && unmasked)
}

/// The outer result records ownership even if restoring RX failed.
pub fn finish(
    clean: bool,
    result: core::result::Result<i32, i32>,
) -> (bool, core::result::Result<i32, i32>) {
    use super::abi::EIO;
    let status = match (clean, result) {
        (false, Ok(0)) => Ok(EIO),
        (false, Err(_)) => Err(EIO),
        _ => result,
    };
    (!clean, status)
}
