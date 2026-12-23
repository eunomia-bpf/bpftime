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
        let mut start = 0;
        for i in used..end {
            if buf.get(i) == Some(&b'\n') || (start == 0 && i + 1 == N) {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    return;
                }
                start = i + 1;
            }
        }
        used = end - start;
        if start < end && end <= N && start != 0 {
            buf.copy_within(start..end, 0);
        }
    }
}

pub fn number(s: &[u8], radix: u32) -> Option<u64> {
    if s.first() == Some(&b'+') || !(2..=36).contains(&radix) {
        return None;
    }
    u64::from_str_radix(core::str::from_utf8(s).ok()?, radix).ok()
}

pub(super) fn header<'a>(cols: &mut impl Iterator<Item = &'a [u8]>) -> Option<(u64, u64, [u8; 4])> {
    let mut range = cols.next()?.split(|&b| b == b'-');
    let lo = number(range.next()?, 16)?;
    let hi = number(range.next()?, 16)?;
    (lo < hi).then_some((lo, hi, cols.next()?.try_into().ok()?))
}

// Only the first chunk contains a header. A pathname continuation can
// itself look like a mapping, even when it starts on a read boundary.
pub fn headers<const N: usize>(
    fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(u64, u64, [u8; 4], &[u8]) -> bool,
) {
    let mut start = true;
    lines::<N>(fill, |line| {
        let first = core::mem::replace(&mut start, line.last() == Some(&b'\n'));
        first
            && header(&mut line.split(|&b| b == b' '))
                .is_some_and(|(lo, hi, perms)| visit(lo, hi, perms, line))
    })
}
