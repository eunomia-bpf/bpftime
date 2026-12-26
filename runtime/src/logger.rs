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

pub const LOG_LEVELS: [&str; 6] = ["trace", "debug", "info", "warning", "error", "critical"];

// The launcher honors the last setting even if unknown. Ring consumers
// ignore unrecognized levels and accept an empty name as the global level.
pub fn level<const CLI: bool>(spec: &[u8], console: bool) -> i32 {
    let logger = if console { "stderr" } else { "bpftime_logger" };
    let trim = if CLI { str::trim } else { str::trim_ascii };
    let mut global = None;
    for entry in spec.rsplit(|&b| b == b',') {
        let mut parts = entry.splitn(2, |&b| b == b'=');
        let first = parts.next().unwrap_or_default();
        let value = parts.next();
        let name = core::str::from_utf8(first).map(trim);
        let local = value.is_some() && name.is_ok_and(|s| s.eq_ignore_ascii_case(logger));
        if !local && value.is_some() && (CLI || name != Ok("")) {
            continue;
        }
        let Ok(value) = core::str::from_utf8(value.unwrap_or(first)).map(trim) else {
            continue;
        };
        let matches = |s: &str| value.eq_ignore_ascii_case(s);
        let n = match LOG_LEVELS.into_iter().position(matches) {
            Some(i) => i as i32,
            None if matches("warn") => 3,
            None if matches("err") => 4,
            None if matches("off") => 6,
            None if CLI => 2,
            None => continue,
        };
        return_if!(local, n);
        global.get_or_insert(n);
    }
    global.unwrap_or(2)
}

pub fn log_level(console: bool) -> i32 {
    let parse = |s: &[u8]| level::<false>(s, console);
    [c"SPDLOG_LEVEL", c"BPFTIME_LOG_LEVEL"]
        .into_iter()
        .find_map(|key| crate::env(key, |v| v.filter(|s| !s.is_empty()).map(parse)))
        .unwrap_or_else(|| parse(b""))
}

pub(crate) fn log_named(ring: &LogRing, lvl: i32, fmt: &core::ffi::CStr, name: &[u8], val: u64) {
    let mut buf = [0; MAX];
    let mut out = buf.iter_mut();
    let result = crate::helper::render(
        fmt.to_bytes_with_nul().iter().copied(),
        [0, val].into_iter(),
        false,
        |_, scratch| {
            scratch.iter_mut().zip(name).for_each(|(d, s)| *d = *s);
            name.len().min(scratch.len())
        },
        |byte, count| out.by_ref().take(count).for_each(|dst| *dst = byte),
    );
    let n = MAX - out.len();
    if let (Ok(()), Some(msg)) = (result, buf.get(..n)) {
        ring.push(lvl, msg);
    }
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
