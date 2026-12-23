// SPDX-License-Identifier: MIT
//! Fixed-size log records on the shared byte ring. Producers never retry.
//! The position tag distinguishes committed records from earlier laps.
#![forbid(unsafe_code)]
record! { LogRing { head: AtomicU64, tail: AtomicU64, data: [AtomicU64; 8192] } }
// Caller-owned copy. Negative levels denote raw trace text.
record! { LogRecord { level: i32, len: u32, data: [u8; 1008] }, Clone, Copy }
use crate::shm::ring::{Ring, Wrap};
impl LogRecord {
    pub const EMPTY: Self = Self {
        level: 0,
        len: 0,
        data: [0; MAX],
    };
}
use core::sync::atomic::{AtomicU64, Ordering::*};
const STRIDE: usize = 1024;
pub const MAX: usize = STRIDE - 16;
const BUSY: u64 = u64::MAX;

pub(crate) fn level(spec: &[u8], console: bool) -> i32 {
    let logger: &[u8] = if console {
        b"stderr"
    } else {
        b"bpftime_logger"
    };
    let mut global = None;
    for entry in spec.rsplit(|&b| b == b',') {
        let mut parts = entry.rsplitn(2, |&b| b == b'=');
        let value = parts.next().unwrap_or_default().trim_ascii();
        let name = parts.next().unwrap_or_default().trim_ascii();
        let Some((_, n)) = [
            ("trace", 0),
            ("debug", 1),
            ("info", 2),
            ("warn", 3),
            ("warning", 3),
            ("err", 4),
            ("error", 4),
            ("critical", 5),
            ("off", 6),
        ]
        .into_iter()
        .find(|(s, _)| value.eq_ignore_ascii_case(s.as_bytes())) else {
            continue;
        };
        return_if!(name.eq_ignore_ascii_case(logger), n);
        if name.is_empty() {
            global.get_or_insert(n);
        }
    }
    global.unwrap_or(2)
}

impl LogRing {
    pub fn slots(&self) -> usize {
        core::mem::size_of_val(&self.data) / STRIDE
    }
    fn ring(&self) -> Option<Ring> {
        Ring::new(
            self.data.as_ptr().cast(),
            self.tail.as_ptr(),
            self.head.as_ptr(),
            core::mem::size_of_val(&self.data),
        )
    }
    fn slot(&self, offset: usize) -> Option<(&AtomicU64, &AtomicU64, &[AtomicU64])> {
        match self.data.get(offset / 8..offset / 8 + STRIDE / 8)? {
            [tag, level, words @ ..] => Some((tag, level, words)),
            _ => None,
        }
    }
    pub fn push(&self, level: i32, bytes: &[u8]) -> Option<()> {
        let ring = self.ring()?;
        let pos = self.head.load(Acquire);
        return_if!(!pos.is_multiple_of(STRIDE as u64), None);
        let slot = ring
            .reserve(pos, self.tail.load(Acquire), STRIDE, Wrap::Pad)
            .ok()?;
        let (tag, kind, words) = self.slot(slot.offset)?;
        self.head
            .compare_exchange(pos, slot.end, AcqRel, Relaxed)
            .ok()?;
        // A producer that died here costs at most one slot. Never overwrite
        // a suspended writer or let a late writer claim a newer generation.
        let old = tag.load(Acquire);
        return_if!(old > pos, None);
        tag.compare_exchange(old, BUSY, Acquire, Relaxed).ok()?;
        kind.store(level as u64, Relaxed);
        let mut input = bytes.iter().copied();
        for word in words.iter().take(bytes.len().div_ceil(8)) {
            let buf = core::array::from_fn(|_| input.next().unwrap_or(0));
            word.store(u64::from_ne_bytes(buf), Relaxed);
        }
        tag.store(pos + 1 + bytes.len().min(MAX) as u64, Release);
        Some(())
    }
    pub fn drain(&self, records: &mut [LogRecord]) -> usize {
        let Some(ring) = self.ring() else { return 0 };
        let mut count = 0;
        let mut pos = self.tail.load(Acquire);
        let end = self.head.load(Acquire);
        // Snapshot a bounded batch. Competing readers copy atomic words
        // before advancing the tail. Only the winner returns the copy.
        for _ in 0..self.slots() {
            let Some(record) = records.get_mut(count) else {
                break;
            };
            if pos >= end {
                break;
            }
            let Some((tag, kind, words)) = self.slot(ring.offset(pos)) else {
                break;
            };
            let len = tag.load(Acquire).wrapping_sub(pos).wrapping_sub(1);
            let level = kind.load(Relaxed) as i32;
            let mut data = [0; MAX];
            if let Some(out) = data.get_mut(..len as usize) {
                let input = words.iter().flat_map(|w| w.load(Relaxed).to_ne_bytes());
                out.iter_mut().zip(input).for_each(|(b, c)| *b = c);
            } else if end - pos <= STRIDE as u64 {
                break;
            }
            let next = pos.wrapping_add(STRIDE as u64);
            if self
                .tail
                .compare_exchange(pos, next, AcqRel, Relaxed)
                .is_err()
            {
                break;
            }
            if len <= MAX as u64 {
                *record = LogRecord {
                    level,
                    len: len as u32,
                    data,
                };
                count += 1;
            }
            pos = next;
        }
        count
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drain_skips_a_dead_producer_without_reusing_its_slot() {
        let ring = LogRing {
            head: AtomicU64::new(STRIDE as u64),
            tail: AtomicU64::new(0),
            data: [const { AtomicU64::new(0) }; 8192],
        };
        ring.data[0].store(BUSY, Relaxed);
        for _ in 0..2 {
            for _ in 0..63 {
                assert!(ring.push(-1, b"ok").is_some());
            }
            assert!(ring.push(-1, b"drop").is_none());
            let mut batch = [LogRecord::EMPTY; 8];
            for _ in 0..7 {
                assert_eq!(ring.drain(&mut batch), 8);
            }
            assert_eq!(ring.drain(&mut batch), 7);
            assert_eq!(ring.drain(&mut batch), 0);
            assert_eq!(ring.data[0].load(Acquire), BUSY);
            assert!(ring.push(-1, b"skip").is_none());
        }
    }
}
