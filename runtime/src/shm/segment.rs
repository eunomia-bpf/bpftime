// SPDX-License-Identifier: MIT
//! Setup writers hold the recovering mutex. Readers acquire published offsets
//! and the session keeps the objects live until all readers quiesce.
#![forbid(unsafe_code)]
use crate::sys::{align_up, shm::Segment};
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering::*};

#[repr(C)]
pub struct Root {
    offset: AtomicUsize,
    name: [AtomicU8; 64],
}

// Length includes the span word. Bit zero marks an allocation.
fn span(s: &Segment, i: usize) -> Option<usize> {
    let n = s.word(i)?.load(Relaxed);
    (n >= 8 && n & 6 == 0 && n & !1 <= s.len() - i).then_some(n)
}

// Layout 1: available at byte 16, then each payload follows start/count/slot.
pub fn allocate(s: &Segment, bytes: usize, align: usize) -> Option<usize> {
    (bytes != 0 && align.is_power_of_two() && align <= s.len()).then_some(())?;
    let mut i = s.first();
    loop {
        let n = span(s, i)?;
        if n & 1 != 0 {
            i += n - 1;
            continue;
        }
        let mut end = i + n;
        while let Some(next) = span(s, end).filter(|n| n & 1 == 0) {
            end += next;
        }
        // Merge before splitting. Tail first keeps the chain intact on owner death.
        let head = s.word(i)?;
        head.store(end - i, Release);
        let p = align_up(s.addr().checked_add(i + 32)?, align)? - s.addr();
        let tail = align_up(p.checked_add(bytes)?, 8)?;
        if tail > end {
            i = end;
            continue;
        }
        let free = s.word(16)?;
        let left = free.load(Relaxed).checked_sub(tail - i)?;
        if tail < end {
            s.word(tail)?.store(end - tail, Release);
        }
        head.store((tail - i) | 1, Release);
        free.store(left, Release);
        s.word(p - 24)?.store(i, Relaxed);
        s.word(p - 8)?.store(0, Relaxed);
        return Some(p);
    }
}
pub fn release(s: &Segment, p: usize) -> Option<()> {
    (s.first() + 32..s.len()).contains(&p).then_some(())?;
    let i = s.word(p - 24)?.load(Relaxed);
    let slot = s.word(p - 8)?.load(Relaxed);
    (s.first()..=p - 32).contains(&i).then_some(())?;
    let n = span(s, i)?;
    let free = s.word(16)?;
    let total = free.load(Relaxed).checked_add(n - 1)?;
    if n & 1 == 0 || total > s.len() || p >= i + n - 1 {
        return None;
    }
    if slot != 0 {
        s.roots().get(slot - 1)?.offset.store(0, Release);
    }
    s.word(i)?.store(n - 1, Release);
    free.store(total, Release);
    Some(())
}

pub fn count(s: &Segment) -> usize {
    s.roots()
        .iter()
        .filter(|r| r.offset.load(Acquire) > 0)
        .count()
}

// Zero requests a lookup. Otherwise publish only if absent.
pub fn root(s: &Segment, name: &[u8], p: usize) -> Option<usize> {
    (name.len() <= 64).then_some(())?;
    let mut free = None;
    for (i, r) in s.roots().iter().enumerate() {
        let off = r.offset.load(Acquire);
        if off == 0 {
            free = Some((i, r));
        } else if r.name.iter().zip(name).all(|(a, b)| a.load(Relaxed) == *b) {
            return Some(off);
        }
    }
    let (i, r) = free?;
    (s.first() + 32..s.len()).contains(&p).then_some(())?;
    s.word(p - 8)?.store(i + 1, Relaxed);
    for (a, b) in r.name.iter().zip(name) {
        a.store(*b, Relaxed);
    }
    r.offset.store(p, Release);
    Some(p)
}
