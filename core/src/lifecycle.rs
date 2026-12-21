//! Retention is deliberate: a callback count never authorizes unmapping.
use crate::{Error, Result};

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
