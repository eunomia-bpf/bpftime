// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::ffi::AsyncRule;
use crate::sys::{self, shm};
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

static GENERATION: AtomicU64 = AtomicU64::new(0);
pub static INITIALIZED: AtomicBool = AtomicBool::new(false);

pub fn generation() -> u64 {
    GENERATION.fetch_add(1, Relaxed).wrapping_add(1)
}

// Publish the new session before any live handlers disappear.
pub fn epoch(word: Option<&AtomicU64>, advance: bool) -> u64 {
    match (word, advance) {
        (Some(n), true) => n.fetch_add(1, AcqRel).wrapping_add(1),
        (Some(n), false) => n.load(Acquire),
        (None, true) => 0,
        (None, false) => u64::MAX - 1,
    }
}

#[cfg(target_os = "linux")]
pub fn lock_path(name: &[u8]) -> [u8; 256] {
    let mut path = [0; 256];
    let name = if name.is_empty() { b"default" } else { name };
    let prefix = b"/tmp/bpftime-shm-";
    let suffix = b".lock";
    let clean = name
        .iter()
        .copied()
        .take(path.len() - prefix.len() - suffix.len() - 1)
        .map(|c| match c {
            b'_' | b'-' | b'.' => c,
            _ if c.is_ascii_alphanumeric() => c,
            _ => b'_',
        });
    let bytes = prefix.iter().copied().chain(clean).chain(*suffix);
    for (out, c) in path.iter_mut().zip(bytes) {
        *out = c;
    }
    path
}

// Accept one POSIX SHM component, with or without a leading slash.
pub fn file(name: &[u8], op: impl FnOnce(&CStr) -> i32) -> i32 {
    let name = name.strip_prefix(b"/").unwrap_or(name);
    if matches!(name, b"" | b"." | b"..") || name.contains(&b'/') || name.len() > 255 {
        return -sys::EINVAL as i32;
    }
    let prefix: &[u8] = if cfg!(target_os = "linux") {
        b"/dev/shm/"
    } else {
        b"/"
    };
    let mut path = [0; 265];
    for (dst, src) in path.iter_mut().zip(prefix.iter().chain(name)) {
        *dst = *src;
    }
    CStr::from_bytes_until_nul(&path).map_or(-sys::EINVAL as i32, op)
}

// segment_mode: only the exclusive creator sizes or rolls back a mapping.
pub fn acquire(name: &[u8], mode: i32) -> (i32, bool) {
    let mut create = matches!(mode, 0 | 1);
    let fd = file(name, |path| {
        if create {
            let fd = shm::segment(path, true, false);
            if mode != 1 || fd != -sys::EEXIST as i32 {
                return fd;
            }
            create = false;
        }
        shm::segment(path, false, mode == 3)
    });
    (fd, create && fd >= 0)
}

pub fn rules(spec: &[u8]) -> impl Iterator<Item = AsyncRule> + '_ {
    spec.split(|&b| b == b',')
        .filter_map(|part| {
            let mut fields = part.rsplitn(2, |&c| c == b':');
            let last = fields.next()?;
            let (pattern, digits) = fields.next().map_or((last, &[][..]), |p| (p, last));
            let pattern = pattern.trim_ascii();
            if pattern.is_empty() {
                return None;
            }
            let mut r = AsyncRule {
                is_index: false,
                prog_index: -1,
                nth: 0,
                pattern: [0; 32],
            };
            for d in digits.iter().filter(|d| d.is_ascii_digit()) {
                r.nth = r.nth.saturating_mul(10).saturating_add(d - b'0').min(32);
            }
            if let [b'#', num @ ..] = pattern {
                if !num.is_empty() {
                    if !num.iter().all(u8::is_ascii_digit) {
                        return None;
                    }
                    r.prog_index = core::str::from_utf8(num).ok()?.parse::<i32>().ok()?;
                    r.is_index = true;
                    r.nth = r.nth.max(1);
                    return Some(r);
                }
            }
            for (dst, &src) in r.pattern.iter_mut().take(31).zip(pattern) {
                *dst = src as _;
            }
            Some(r)
        })
        .take(16)
}

impl AsyncRule {
    pub fn matches(&self, name: &[u8], index: i32) -> bool {
        if (self.nth == 0) != (index < 0) {
            return false;
        }
        if self.is_index {
            return self.prog_index == index;
        }
        // '*' is the only wildcard. Backtrack to the last star on mismatch.
        let mut p = self.pattern.as_slice();
        let mut text = name;
        let mut star = None;
        while let Some((&c, tail)) = text.split_first() {
            match p.split_first() {
                Some((&b, rest)) if b as u8 == b'*' => {
                    p = rest;
                    star = Some((p, tail));
                }
                Some((&b, rest)) if b as u8 == c => {
                    p = rest;
                    text = tail;
                }
                _ => match star.take() {
                    Some((pat, retry)) => {
                        p = pat;
                        text = retry;
                        star = retry.get(1..).map(|r| (pat, r));
                    }
                    None => return false,
                },
            }
        }
        p.iter().take_while(|&&b| b != 0).all(|&b| b as u8 == b'*')
    }
}
