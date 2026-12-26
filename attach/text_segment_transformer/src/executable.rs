// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use bpftime_attach_common::{lines, maps};
use core::ops::Range;

pub fn mappings<'a>(
    excluded: &'a [u8],
    excluded_id: Option<[u64; 3]>,
    mut visit: impl FnMut(Range<usize>, i32) + 'a,
) -> impl FnMut(&mut [u8]) -> bool + 'a {
    // Only the first window contains the header. Compare the pathname
    // incrementally so even a very long excluded path needs no allocation.
    let mut rest = None;
    maps::records(move |vma, offset, chunk| {
        let line = chunk.strip_suffix(b"\n");
        let bytes = line.unwrap_or(chunk);
        let cur = if offset == 0 { Some(excluded) } else { rest };
        rest = cur.and_then(|path| path.strip_prefix(bytes));
        let skip = offset == 0 && matches!(bytes, b"" | b"[stack]" | b"[vsyscall]");
        let keep = line.is_some() && excluded_id != Some(vma.id) && !matches!(rest, Some([]));
        if keep && vma.lo != 0 && vma.perms[2] == b'x' && !skip {
            visit(vma.lo as usize..vma.hi as usize, maps::prot(vma.perms));
        }
        false
    })
}

#[cfg(not(test))]
pub fn scan(excluded: Option<&core::ffi::CStr>, visit: impl FnMut(Range<usize>, i32)) {
    // Match AGENT_SO by inode/device id (handles symlinks without realpath) and path.
    let bytes = excluded.map_or(&b""[..], core::ffi::CStr::to_bytes);
    let id = excluded
        .filter(|p| !p.is_empty())
        .and_then(bpftime_attach_common::linux::id);
    lines::<8192>(maps::reader(), mappings(bytes, id, visit));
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
        lines::<8192>(
            |buf| {
                let n = buf.len().min(remaining.len()).min(317);
                buf[..n].copy_from_slice(&remaining[..n]);
                remaining = &remaining[n..];
                n
            },
            mappings(excluded, None, |range, perm| {
                assert_eq!(expected.next(), Some((range, perm)))
            }),
        );
        assert_eq!(expected.next(), None);
    }
}
