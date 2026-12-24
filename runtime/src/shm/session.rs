// SPDX-License-Identifier: MIT
use crate::sys::{self, shm};
use crate::AsyncRule;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU64};
pub static GENERATION: AtomicU64 = AtomicU64::new(0);
pub static INITIALIZED: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
pub fn lock_path(name: &[u8]) -> [u8; 256] {
    let mut path = [0; 256];
    let name = if name.is_empty() { b"default" } else { name };
    let prefix = b"/tmp/bpftime-shm-";
    let suffix = b".lock";
    let n = name.len().min(path.len() - prefix.len() - suffix.len() - 1);
    let clean = name.iter().take(n).map(|&c| match c {
        b'_' | b'-' | b'.' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' => c,
        _ => b'_',
    });
    let bytes = prefix.iter().copied().chain(clean).chain(*suffix);
    path.iter_mut().zip(bytes).for_each(|(d, b)| *d = b);
    path
}

// Accept one POSIX SHM component, with or without a leading slash.
pub fn file(name: &[u8], op: impl FnOnce(&CStr) -> i32) -> i32 {
    let name = name.strip_prefix(b"/").unwrap_or(name);
    return_if!(
        matches!(name, b"" | b"." | b"..") || name.contains(&b'/') || name.len() > 255,
        -sys::EINVAL as i32
    );
    #[cfg(target_os = "linux")]
    let prefix = b"/dev/shm/";
    #[cfg(not(target_os = "linux"))]
    let prefix = b"/";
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
            return_if!(mode != 1 || fd != -sys::EEXIST as i32, fd);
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
                for (dst, &src) in r.pattern.iter_mut().take(31).zip(pattern) {
                    *dst = src as _;
                }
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
        let Some(suffix) = parts.next_back() else {
            return name == prefix;
        };
        let text = name
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(suffix));
        let mut rest = some_or_return!(text, false);
        for part in parts.filter(|s| !s.is_empty()) {
            let pos = rest.windows(part.len()).position(|s| s == part);
            rest = some_or_return!(pos.and_then(|i| rest.get(i + part.len()..)), false);
        }
        true
    }
}
