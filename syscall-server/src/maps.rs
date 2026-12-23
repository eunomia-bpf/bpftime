// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use bpftime_attach_common::maps::{self, range};

type Range = (u64, u64);
pub type Link = (i32, Range);

pub fn parse(path: &[u8]) -> Option<Link> {
    let mut parts = path.strip_prefix(b"/proc/")?.splitn(2, |&b| b == b'/');
    let pid = match parts.next()? {
        b"self" => super::getpid(),
        p => core::str::from_utf8(p).ok()?.parse().ok()?,
    };
    (pid > 0).then_some((pid, range(parts.next()?.strip_prefix(b"map_files/")?)?))
}

#[repr(C)]
pub struct File {
    pub dev: u64,
    pub ino: u64,
}
impl File {
    pub fn matches(&self, st: &Self) -> bool {
        if self.ino != 0 {
            st.ino == self.ino
        } else {
            st.dev == self.dev
        }
    }
}

// Keep filenames as bytes, including embedded spaces and non-UTF-8 names.
fn mapping(line: &mut [u8], out: &mut [u8]) -> Option<File> {
    let (v, path) = maps::parse(line)?;
    let start = line.len() - path.len();
    let end = line.len() - usize::from(path.ends_with(b"\r\n"));
    if end < line.len() {
        *line.get_mut(end - 1)? = b'\n';
    }
    let bytes = maps::decode(line.get_mut(start..end)?)?.to_bytes_with_nul();
    out.get_mut(..bytes.len())?.copy_from_slice(bytes);
    let [ino, major, minor] = v.id;
    let dev =
        ((major & 4095) << 8) | ((major & !4095) << 32) | (minor & 255) | ((minor & !255) << 12);
    Some(File { dev, ino })
}

pub fn scan(wanted: Range, out: &mut [u8], read: impl FnMut(&mut [u8]) -> usize) -> Option<File> {
    let mut result = None;
    maps::headers::<8192>(read, |lo, hi, _, chunk| {
        if (lo, hi) != wanted {
            return false;
        }
        result = mapping(chunk, out);
        result.is_some()
    });
    result
}

#[test]
fn split_escaped_name() {
    let mut chunks = b"0-1 r--p 0 08:01 42   /a\\012b\xff\n".chunks(3);
    let mut path = [0; 6];
    let file = scan((0, 1), &mut path, |buf| {
        let chunk = chunks.next().unwrap_or_default();
        buf[..chunk.len()].copy_from_slice(chunk);
        chunk.len()
    });
    assert_eq!(file.map(|f| f.ino), Some(42));
    assert_eq!(&path, b"/a\nb\xff\0");
}
