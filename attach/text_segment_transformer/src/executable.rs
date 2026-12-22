// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ops::Range;

fn mapping(line: &[u8]) -> Option<(Range<usize>, i32, &[u8])> {
    let mut fields = line.splitn(6, |&b| b == b' ');
    let mut range = fields.next()?.split(|&b| b == b'-');
    let mut hex = || usize::from_str_radix(core::str::from_utf8(range.next()?).ok()?, 16).ok();
    let range = hex()?..hex()?;
    let [r, w, b'x', _] = *fields.next()? else {
        return None;
    };
    let path = fields.nth(3)?.trim_ascii_start();
    if range.start == 0 || range.is_empty() || matches!(path, b"" | b"[stack]" | b"[vsyscall]") {
        return None;
    }
    let perm = 4 | i32::from(r == b'r') | (i32::from(w == b'w') << 1);
    Some((range, perm, path))
}

pub fn mappings<'a>(
    excluded: &'a [u8],
    mut visit: impl FnMut(Range<usize>, i32) + 'a,
) -> impl FnMut(&mut [u8]) -> bool + 'a {
    // Only the first window contains the header. Compare the pathname
    // incrementally so even a very long excluded path needs no allocation.
    let mut continuation = false;
    let mut pending = None;
    let mut rest = Some(excluded);
    move |chunk| {
        let line = chunk.strip_suffix(b"\n");
        let bytes = line.unwrap_or(chunk);
        if continuation {
            rest = rest.and_then(|path| path.strip_prefix(bytes));
        } else {
            pending = mapping(bytes).map(|(range, perm, path)| {
                rest = excluded.strip_prefix(path);
                (range, perm)
            });
        }
        continuation = line.is_none();
        if !continuation && !matches!(rest, Some([])) {
            if let Some((range, perm)) = pending.take() {
                visit(range, perm);
            }
        }
        false
    }
}

#[test]
fn executable_mapping_across_windows() {
    const NEXT: &[u8] = b"5000-6000 --xp 0 08:01 3 /next\n";
    let mut input = [b'x'; 9752 + NEXT.len()];
    let first = b"1000-2000 r-xp 0 08:01 1 /";
    input[..first.len()].copy_from_slice(first);
    // A pathname continuation can itself look like a valid mapping.
    let fake = b"3000-4000 rwxp 0 08:01 2 /";
    input[8192..8192 + fake.len()].copy_from_slice(fake);
    input[9751] = b'\n';
    input[9752..].copy_from_slice(NEXT);
    let expected = [(0x1000..0x2000, 5), (0x5000..0x6000, 4)];
    let path = &input[first.len() - 1..9751];
    for (excluded, records) in [(&b"/other"[..], &expected[..]), (path, &expected[1..])] {
        let mut remaining = &input[..];
        let mut expected = records.iter().cloned();
        bpftime_attach_common::lines::<8192>(
            |buf| {
                let n = buf.len().min(remaining.len()).min(317);
                buf[..n].copy_from_slice(&remaining[..n]);
                remaining = &remaining[n..];
                n
            },
            mappings(excluded, |range, perm| {
                assert_eq!(expected.next(), Some((range, perm)))
            }),
        );
        assert_eq!(expected.next(), None);
    }
}
