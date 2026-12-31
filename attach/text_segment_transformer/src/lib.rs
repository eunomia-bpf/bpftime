// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![deny(unsafe_code)]
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
#[cfg(target_arch = "x86_64")]
use {bpftime_runtime::maps, core::ops::Range};
#[cfg(all(target_arch = "x86_64", not(test)))]
mod trampoline;
#[cfg(not(test))]
mod transformer;
#[cfg(target_arch = "x86_64")]
mod x86_decode;

#[cfg(target_arch = "x86_64")]
pub(crate) fn mappings<'a>(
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
        rest = if offset == 0 { Some(excluded) } else { rest }.and_then(|p| p.strip_prefix(bytes));
        let skip = offset == 0 && matches!(bytes, b"" | b"[stack]" | b"[vsyscall]");
        let keep = line.is_some() && excluded_id != Some(vma.id) && !matches!(rest, Some([]));
        if keep && vma.lo != 0 && vma.perms[2] == b'x' && !skip {
            visit(vma.lo as usize..vma.hi as usize, maps::prot(vma.perms));
        }
        false
    })
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn executable_mapping_across_windows() {
    use bpftime_runtime::maps::lines;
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
