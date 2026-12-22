//! Each site owns a private W^X page. The front slot holds the entry and
//! continuation, the back slot holds relocated code or a GOT tail.
use crate::{Error, Result};

/// Return the half-open byte range within the trampoline page.
pub fn slot(page: usize, index: usize) -> Result<(usize, usize)> {
    if index >= 2 || page < 4096 {
        return Err(Error::Capacity);
    }
    if index == 0 {
        Ok((0, 128))
    } else {
        Ok((128, 512))
    }
}

/// Return the page-aligned start and byte length covering the write.
/// Reject empty ranges and overflow when rounding up the exclusive end.
pub fn pages(at: usize, len: usize, page: usize) -> Result<(usize, usize)> {
    if !valid_page(page) || len == 0 {
        return Err(Error::Invalid);
    }
    let mask = page - 1;
    let start = at & !mask;
    let end = at
        .checked_add(len)
        .and_then(|n| n.checked_add(mask))
        .ok_or(Error::Range)?
        & !mask;
    Ok((start, end - start))
}

/// pc is the address of the branch instruction itself.
pub fn reachable(pc: u64, to: u64, arm: bool) -> bool {
    let d = to as i128 - pc as i128;
    if arm {
        (pc | to) & 3 == 0 && (-134217728..134217728).contains(&d)
    } else {
        pc <= u64::MAX - 5 && (-2147483643..2147483653).contains(&d)
    }
}

/// Check the page nearest the branch address in `[low, high)` for reachability.
/// The OS adapter must still claim the address without replacing a mapping.
pub fn hole(low: usize, high: usize, pc: usize, page: usize, arm: bool) -> Option<usize> {
    if !valid_page(page) {
        return None;
    }
    let mask = page - 1;
    let first = larger(low, page).checked_add(mask)? & !mask;
    let last = high.checked_sub(page)? & !mask;
    if first > last {
        return None;
    }
    let at = smaller(larger(pc & !mask, first), last);
    if reachable(pc as u64, at as u64, arm) {
        Some(at)
    } else {
        None
    }
}

/// Read the kernel-provided key/value pairs without trusting the final pair.
pub fn aux(data: &[usize], key: usize) -> Result<usize> {
    let mut i = 0;
    while i + 1 < data.len() {
        if data[i] == key {
            return Ok(data[i + 1]);
        }
        i += 2;
    }
    Err(Error::Unsupported)
}

pub fn valid_page(page: usize) -> bool {
    page >= 4096 && page & (page - 1) == 0
}

// The extraction backend lacks Ord::max and Ord::min.
pub(crate) fn larger(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

pub(crate) fn smaller(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}

pub fn search(pc: usize, arm: bool) -> (usize, usize) {
    let range = if arm { 1 << 27 } else { 1 << 31 };
    (pc.saturating_sub(range), pc.saturating_add(range))
}

/// Consume the gap preceding a mapped region. Shared by both region walkers.
pub fn candidate(
    out: &mut [usize; 64],
    n: usize,
    pc: usize,
    page: usize,
    arm: bool,
    low: usize,
    high: usize,
) -> usize {
    match hole(low, high, pc, page, arm) {
        Some(at) => crate::maps::rank(out, n, pc, at),
        None => n,
    }
}
