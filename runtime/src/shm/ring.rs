// SPDX-License-Identifier: MIT

//! Byte positions in a power-of-two ring. Callers publish only after writing.
use crate::sys::{align_up, E2BIG, EINVAL, ENOSPC};
use core::sync::atomic::{AtomicU64, Ordering::Acquire};
pub(crate) struct Ring(usize);
pub(crate) enum Wrap {
    /// Insert tail padding so the record stays contiguous.
    Pad,
    /// Split the record across the end, keeping one byte free.
    Split,
}
record! { Reservation { offset:usize, padding:usize, end:u64 } }
impl Ring {
    pub fn new(cap: usize) -> Option<Self> {
        cap.is_power_of_two().then_some(Self(cap))
    }
    pub fn record_size(header: usize, payload: usize) -> Option<usize> {
        align_up(header.checked_add(payload)?, 8)
    }
    pub fn offset(&self, pos: u64) -> usize {
        pos as usize & (self.0 - 1)
    }
    pub fn span(&self, pos: u64) -> (usize, usize) {
        let offset = self.offset(pos);
        (offset, self.0 - offset)
    }
    pub fn reserve(
        &self,
        head: u64,
        tail: u64,
        size: usize,
        wrap: Wrap,
    ) -> Result<Reservation, i64> {
        let (offset, remaining) = self.span(head);
        let split = matches!(wrap, Wrap::Split);
        return_if!(size > self.0, Err(if split { -ENOSPC } else { -E2BIG }));
        let limit = self.0 - usize::from(split);
        let padding = if !split && size > remaining {
            remaining
        } else {
            0
        };
        let invalid = if split { -EINVAL } else { -ENOSPC };
        let start = head.checked_add(padding as u64).ok_or(invalid)?;
        let used = start.checked_sub(tail).ok_or(invalid)?;
        return_if!(size > limit || used > (limit - size) as u64, Err(-ENOSPC));
        let end = start.checked_add(size as u64).ok_or(invalid)?;
        Ok(Reservation {
            offset,
            padding,
            end,
        })
    }
}
pub fn query(tail: &AtomicU64, head: &AtomicU64, capacity: u32, flags: u64) -> u64 {
    match flags {
        0 => {
            let consumed = tail.load(Acquire);
            head.load(Acquire).wrapping_sub(consumed)
        }
        1 => capacity as u64,
        2 => tail.load(Acquire),
        3 => head.load(Acquire),
        _ => 0,
    }
}
