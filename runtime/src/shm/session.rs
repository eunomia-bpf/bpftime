// SPDX-License-Identifier: MIT
use crate::AsyncRule;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU64};
pub static GENERATION: AtomicU64 = AtomicU64::new(0);
pub static INITIALIZED: AtomicBool = AtomicBool::new(false);
// Decision: runtime only names /dev/shm/<name>; no /tmp lock files.
pub fn path<'a>(buf: &'a mut [u8; 265], name: &[u8]) -> Result<&'a CStr, i32> {
    let name = name.strip_prefix(b"/").unwrap_or(name);
    let invalid = matches!(name, b"" | b"." | b"..") || name.contains(&b'/');
    return_if!(invalid || name.len() > 255, Err(crate::INVALID));
    let prefix: &[u8] = if cfg!(target_os = "linux") {
        b"/dev/shm/"
    } else {
        b"/"
    };
    buf.iter_mut()
        .zip(prefix.iter().chain(name).chain(&[0]))
        .for_each(|(d, b)| *d = *b);
    CStr::from_bytes_until_nul(buf).map_err(|_| crate::INVALID)
}

pub fn rules(spec: &[u8]) -> impl Iterator<Item = AsyncRule> + '_ {
    spec.split(|&b| b == b',')
        .filter_map(|part| {
            let split = part.iter().rposition(|&c| c == b':').unwrap_or(part.len());
            let (pattern, digits) = part.split_at(split);
            let pattern = pattern.trim_ascii();
            return_if!(pattern.is_empty(), None);
            let mut r = AsyncRule {
                prog_index: -1,
                ..Default::default()
            };
            for d in digits.iter().filter(|d| d.is_ascii_digit()) {
                r.nth = r.nth.saturating_mul(10).saturating_add(d - b'0').min(32);
            }
            if let Some(num) = pattern.strip_prefix(b"#").filter(|n| !n.is_empty()) {
                return_if!(!num.iter().all(u8::is_ascii_digit), None);
                r.prog_index = core::str::from_utf8(num).ok()?.parse().ok()?;
                r.is_index = true;
                r.nth = r.nth.max(1);
            } else {
                crate::config::copy(&mut r.pattern, pattern.get(..31).unwrap_or(pattern));
            }
            Some(r)
        })
        .take(16)
}
impl AsyncRule {
    pub fn matches(&self, name: &[u8], index: i32) -> bool {
        return_if!((self.nth == 0) != (index < 0), false);
        return_if!(self.is_index, self.prog_index == index);
        // Anchor the ends, then consume the literal runs between stars in order.
        let bytes = self.pattern.map(|b| b as u8);
        let pattern = bytes.split(|&b| b == 0).next().unwrap_or_default();
        let mut parts = pattern.split(|&b| b == b'*');
        let prefix = parts.next().unwrap_or_default();
        let suffix = some_or_return!(parts.next_back(), name == prefix);
        let text = some_or_return!(name.strip_prefix(prefix), false);
        let mut rest = some_or_return!(text.strip_suffix(suffix), false);
        for part in parts.filter(|s| !s.is_empty()) {
            let pos = rest.windows(part.len()).position(|s| s == part);
            rest = some_or_return!(pos.and_then(|i| rest.get(i + part.len()..)), false);
        }
        true
    }
}
