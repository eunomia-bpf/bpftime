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
    while used < N {
        let n = fill(&mut buf[used..]);
        return_if!(n == 0 || n > N - used);
        let end = used + n;
        let mut start = 0;

        // Search only the new bytes. A full window with no newline is
        // delivered as a fragment, leaving the next read the entire buffer.
        while let Some(i) = buf[used..end].iter().position(|&b| b == b'\n') {
            used += i + 1;
            return_if!(visit(&mut buf[start..used]));
            start = used;
        }

        used = end - start;
        if used == N {
            return_if!(visit(&mut buf));
            used = 0;
        } else if start != 0 && used != 0 {
            buf.copy_within(start..end, 0);
        }
    }
}

#[inline]
pub fn number(s: &[u8], base: u32) -> Option<u64> {
    return_if!(s.is_empty() || !(2..=36).contains(&base), None);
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
