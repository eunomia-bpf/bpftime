// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[inline(never)]
pub fn lines<const N: usize>(
    mut fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(&mut [u8]) -> bool,
) {
    let mut buf = [0; N];
    let mut used = 0;
    while let Some(rest) = buf.get_mut(used..) {
        let n = fill(rest);
        if n == 0 || n > rest.len() {
            break;
        }
        let end = used + n;
        let Some(mut tail) = buf.get_mut(..end) else {
            break;
        };
        while let Some(bytes) = tail.get(used..) {
            let len = match bytes.iter().position(|&b| b == b'\n') {
                Some(i) => used + i + 1,
                None if tail.len() == N => N,
                None => break,
            };
            let Some((line, rest)) = tail.split_at_mut_checked(len) else {
                return;
            };
            if visit(line) {
                return;
            }
            tail = rest;
            used = 0;
        }
        used = tail.len();
        if used != 0 && used < end {
            buf.copy_within(end - used..end, 0);
        }
    }
}

#[inline]
pub fn number(s: &[u8], base: u32) -> Option<u64> {
    if s.is_empty() || !(2..=36).contains(&base) {
        return None;
    }
    s.iter().try_fold(0u64, |v, &b| {
        v.checked_mul(base as u64)?
            .checked_add((b as char).to_digit(base)? as u64)
    })
}

#[inline]
pub fn range(s: &[u8]) -> Option<(u64, u64)> {
    let mut parts = s.splitn(2, |&b| b == b'-');
    let (lo, hi) = (number(parts.next()?, 16)?, number(parts.next()?, 16)?);
    (lo < hi).then_some((lo, hi))
}

#[inline]
pub fn header<'a>(cols: &mut impl Iterator<Item = &'a [u8]>) -> Option<(u64, u64, [u8; 4])> {
    let (lo, hi) = range(cols.next()?)?;
    Some((lo, hi, cols.next()?.try_into().ok()?))
}

// Only the first chunk contains a header. A pathname continuation can
// itself look like a mapping, even when it starts on a read boundary.
pub fn headers<const N: usize>(
    fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(u64, u64, [u8; 4], &mut [u8]) -> bool,
) {
    let mut start = true;
    lines::<N>(fill, |line| {
        let first = core::mem::replace(&mut start, line.last() == Some(&b'\n'));
        first
            && header(&mut line.split(|&b| b == b' '))
                .is_some_and(|(lo, hi, perms)| visit(lo, hi, perms, line))
    })
}
