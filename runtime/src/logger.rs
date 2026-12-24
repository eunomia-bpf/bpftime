// SPDX-License-Identifier: MIT
//! Fixed-size log records on the shared byte ring. Producers never retry.
//! The position tag distinguishes committed records from earlier laps.
pub use crate::shm::ring::LogRing;
#[cfg(test)]
use crate::shm::ring::{BUSY, STRIDE};
#[cfg(test)]
use core::sync::atomic::{AtomicU64, Ordering::*};
// Caller-owned copy. Negative levels denote raw trace text.
record! { LogRecord { level: i32, len: u32, data: [u8; 1008] }, Clone, Copy }
impl LogRecord {
    pub const EMPTY: Self = Self {
        level: 0,
        len: 0,
        data: [0; MAX],
    };
}
pub const MAX: usize = crate::shm::ring::STRIDE - 16;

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
