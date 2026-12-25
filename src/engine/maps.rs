//! Linux mapping boundaries and shared near-page selection.
use super::{layout, Error, Result};

fn hex(b: &[u8], i: &mut usize, sep: u8) -> Option<usize> {
    let mut n = 0usize;
    let start = *i;
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == sep && *i > start + 1 {
            return Some(n);
        }
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => return None,
        };
        n = n.checked_mul(16)?.checked_add(d as usize)?;
    }
    None
}

fn region(b: &[u8], i: &mut usize) -> Option<(usize, usize, usize)> {
    let start = hex(b, i, b'-')?;
    let end = hex(b, i, b' ')?;
    let flags = permissions(b, *i)?;
    while *i < b.len() {
        *i += 1;
        if b[*i - 1] == b'\n' {
            break;
        }
    }
    Some((start, end, flags))
}

/// Parse a single `/proc/self/maps` VMA line into `(start, end, perms)`.
pub fn parse_line(b: &[u8]) -> Option<(usize, usize, usize)> {
    region(b, &mut 0)
}

/// Advance contiguous coverage across adjacent regions with `perms == want`.
pub fn cover(cov: usize, end: usize, a: usize, z: usize, perms: usize, want: usize) -> usize {
    if cov < end && perms == want && a <= cov && cov < z {
        layout::smaller(z, end)
    } else {
        cov
    }
}

/// Accumulate a slice with at most a trailing `\n` into a 512-byte line prefix; return true on `\n`.
pub fn push_line(line: &mut [u8; 512], used: &mut usize, trunc: &mut bool, part: &[u8]) -> bool {
    let mut i = 0;
    while i < part.len() {
        let b = part[i];
        if i + 1 == part.len() && b == b'\n' {
            return true;
        }
        if *used < 512 {
            line[*used] = b;
            *used += 1;
        } else {
            *trunc = true;
        }
        i += 1;
    }
    false
}

pub fn lookup(b: &[u8], addr: usize, len: usize) -> Result<usize> {
    let end = addr.checked_add(len).ok_or(Error::Range)?;
    let mut i = 0;
    while let Some((lo, hi, p)) = region(b, &mut i) {
        if lo <= addr && end <= hi {
            return Ok(p);
        }
    }
    Err(Error::Unsupported)
}

/// Keep the nearest 64 candidate pages in ascending distance order.
pub fn rank(out: &mut [usize; 64], mut n: usize, pc: usize, v: usize) -> usize {
    let mut j = n;
    while j > 0 && j <= 64 && distance(out[j - 1], pc) > distance(v, pc) {
        if j < 64 {
            out[j] = out[j - 1]
        }
        j -= 1;
    }
    if j < 64 {
        out[j] = v;
        n = layout::smaller(n + 1, 64)
    }
    n
}

#[allow(
    clippy::manual_abs_diff,
    reason = "abs_diff is missing from the Lean core library"
)]
fn distance(a: usize, b: usize) -> usize {
    if a >= b {
        a - b
    } else {
        b - a
    }
}

fn permissions(b: &[u8], pos: usize) -> Option<usize> {
    let p: [u8; 3] = super::window(b, pos, 3).ok()?.try_into().ok()?;
    Some((p[0] == b'r') as usize | ((p[1] == b'w') as usize * 2) | ((p[2] == b'x') as usize * 4))
}

fn threads_header(status: &[u8], start: usize) -> bool {
    super::window(status, start, 8) == Ok(b"Threads:")
}

fn line_end(status: &[u8], end: usize) -> bool {
    end == status.len() || (end < status.len() && status[end] == b'\n')
}

fn threads_value(status: &[u8], start: usize, end: usize) -> bool {
    if start >= end || end > status.len() {
        return false;
    }
    let mut i = start;
    while i < end && i < status.len() && (status[i] == b' ' || status[i] == b'\t') {
        i += 1;
    }
    if i == start || i >= end || i >= status.len() || status[i] != b'1' {
        return false;
    }
    i += 1;
    if i < end && i < status.len() && status[i] == b'\r' {
        i += 1;
    }
    i == end && end <= status.len()
}

/// Accept only an exact, unique Linux Threads field containing the value one.
pub fn single_threaded(status: &[u8]) -> bool {
    let (mut start, mut end, mut found) = (0, 0, false);
    while end <= status.len() {
        if line_end(status, end) {
            if end - start >= 8 && threads_header(status, start) {
                if found || !threads_value(status, start + 8, end) {
                    return false;
                }
                found = true;
            }
            if end == status.len() {
                return found;
            }
            start = end + 1;
        }
        end += 1;
    }
    false
}

/// Do not accept prefixes such as "bti" as the kernel's two-byte token.
pub fn bti_token(token: &[u8]) -> bool {
    token.len() == 2 && token[0] == b'b' && token[1] == b't'
}

/// At a new VMA header a pending target means its VmFlags were missing.
pub fn next_vma(pending: bool, hit: bool) -> core::result::Result<bool, i32> {
    if pending {
        Err(super::abi::EOPNOTSUPP)
    } else {
        Ok(hit)
    }
}

/// Reject missing and repeated status fields before interpreting the digits.
pub fn unique_field(first: Option<&[u8]>, duplicate: bool) -> core::result::Result<&[u8], i32> {
    match first {
        Some(bytes) if !duplicate => Ok(bytes),
        _ => Err(super::abi::EBUSY),
    }
}
