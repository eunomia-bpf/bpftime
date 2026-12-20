// SPDX-License-Identifier: MIT

//! Byte positions in a power-of-two ring. Callers publish only after writing.
use super::atomic::align_up;
use core::ptr;

pub(crate) const E2BIG: i32 = 7;
pub(crate) const EINVAL: i32 = 22;
pub(crate) const ENOSPC: i32 = 28;

pub(crate) struct Ring(usize);

pub(crate) enum Wrap {
    /// Insert tail padding so the record stays contiguous.
    Pad,
    /// Split the record across the end, keeping one byte free.
    Split,
}

pub(crate) struct Reservation {
    pub offset: usize,
    pub padding: usize,
    pub end: u64,
}

#[forbid(unsafe_code)]
impl Ring {
    pub fn new(data: *const u8, tail: *const u64, head: *const u64, cap: usize) -> Option<Self> {
        (!data.is_null() && !tail.is_null() && !head.is_null() && cap.is_power_of_two())
            .then_some(Self(cap))
    }

    pub fn record_size(header: usize, payload: usize) -> Option<usize> {
        align_up(header.checked_add(payload)?, 8)
    }

    pub fn offset(&self, pos: u64) -> usize {
        pos as usize & (self.0 - 1)
    }

    fn span(&self, pos: u64) -> (usize, usize) {
        let offset = self.offset(pos);
        (offset, self.0 - offset)
    }

    pub fn reserve(
        &self,
        head: u64,
        tail: u64,
        size: usize,
        wrap: Wrap,
    ) -> Result<Reservation, i32> {
        let (offset, remaining) = self.span(head);
        let (padding, limit, invalid) = match wrap {
            Wrap::Pad if size > self.0 => return Err(-E2BIG),
            Wrap::Pad => (
                if size > remaining { remaining } else { 0 },
                self.0,
                -ENOSPC,
            ),
            Wrap::Split if size > self.0 => return Err(-ENOSPC),
            Wrap::Split => (0, self.0 - 1, -EINVAL),
        };
        let start = head.checked_add(padding as u64).ok_or(invalid)?;
        let used = start.checked_sub(tail).ok_or(invalid)?;
        if size > limit || used > (limit - size) as u64 {
            return Err(-ENOSPC);
        }
        let end = start.checked_add(size as u64).ok_or(invalid)?;
        Ok(Reservation {
            offset,
            padding,
            end,
        })
    }
}

impl Ring {
    /// Copy one part of a reserved split record from non-overlapping storage.
    #[inline]
    pub unsafe fn write(&self, base: *mut u8, pos: u64, src: *const u8, len: usize) {
        let (off, first) = self.span(pos);
        if len <= first {
            ptr::copy_nonoverlapping(src, base.add(off), len);
        } else {
            Self::write_split(base, off, src, len, first);
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn write_split(base: *mut u8, off: usize, src: *const u8, len: usize, first: usize) {
        ptr::copy_nonoverlapping(src, base.add(off), first);
        ptr::copy_nonoverlapping(src.add(first), base, len - first);
    }
}
