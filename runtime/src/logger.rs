// SPDX-License-Identifier: MIT
pub use crate::shm::ring::LogRing;
use crate::shm::ring::STRIDE;
// Caller-owned copy. Negative levels denote raw trace text.
record! { LogRecord { level: i32, len: u32, data: [u8; 1008] }, Clone, Copy }
impl LogRecord {
    pub const EMPTY: Self = Self {
        level: 0,
        len: 0,
        data: [0; MAX],
    };
}
pub const MAX: usize = STRIDE - 16;

pub(crate) fn level(spec: &[u8], console: bool) -> i32 {
    let logger = if console { "stderr" } else { "bpftime_logger" };
    let mut global = None;
    for entry in spec.rsplit(|&b| b == b',') {
        let mut parts = entry.rsplitn(2, |&b| b == b'=');
        let value = parts.next().unwrap_or_default().trim_ascii();
        let name = parts.next().unwrap_or_default().trim_ascii();
        let levels = ["trace", "debug", "info", "warn", "err", "critical", "off"];
        let mut names = levels
            .into_iter()
            .enumerate()
            .chain([(3, "warning"), (4, "error")]);
        let matches = |(_, s): &(usize, &str)| value.eq_ignore_ascii_case(s.as_bytes());
        let Some((i, _)) = names.find(matches) else {
            continue;
        };
        let n = i as i32;
        return_if!(name.eq_ignore_ascii_case(logger.as_bytes()), n);
        if name.is_empty() {
            global.get_or_insert(n);
        }
    }
    global.unwrap_or(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shm::ring::LOG_BUSY as BUSY;
    use core::sync::atomic::{AtomicU64, Ordering::*};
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
