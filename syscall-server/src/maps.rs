// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

type Range = (u64, u64);
fn hex(s: &[u8]) -> Option<u64> {
    u64::from_str_radix(core::str::from_utf8(s).ok()?, 16).ok()
}
fn range(s: &[u8]) -> Option<Range> {
    let mut parts = s.splitn(2, |&b| b == b'-');
    let (a, b) = (hex(parts.next()?)?, hex(parts.next()?)?);
    (a < b).then_some((a, b))
}

pub fn parse(path: &[u8]) -> Option<(i32, Range)> {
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
fn mapping(line: &[u8], wanted: Range, out: &mut [u8]) -> Option<File> {
    let mut fields = line.splitn(6, |&b| b == b' ');
    if range(fields.next()?)? != wanted {
        return None;
    }
    let mut dev = fields.nth(2)?.split(|&b| b == b':');
    let (major, minor) = (hex(dev.next()?)?, hex(dev.next()?)?);
    let ino = core::str::from_utf8(fields.next()?).ok()?.parse().ok()?;
    let path = fields.next()?.trim_ascii_start();
    let mut bytes = path.strip_suffix(b"\r").unwrap_or(path).iter();
    let mut dst = out.iter_mut();
    while let Some(&b) = bytes.next() {
        if b == b'\\' {
            if let [a @ b'0'..=b'7', b @ b'0'..=b'7', c @ b'0'..=b'7', ..] = bytes.as_slice() {
                let octal = ((a & 7) << 6) | ((b & 7) << 3) | (c & 7);
                bytes.nth(2);
                *dst.next()? = octal;
                continue;
            }
        }
        *dst.next()? = b;
    }
    *dst.next()? = 0;
    let name = core::ffi::CStr::from_bytes_until_nul(out).ok()?.to_bytes();
    let dev =
        ((major & 4095) << 8) | ((major & !4095) << 32) | (minor & 255) | ((minor & !255) << 12);
    (name.starts_with(b"/") && !name.ends_with(b" (deleted)")).then_some(File { dev, ino })
}

// Move an incomplete line without a panicking slice range.
pub(super) fn keep_tail(data: &mut [u8], offset: usize) -> Option<usize> {
    let len = data.len().checked_sub(offset)?;
    for i in 0..len {
        let byte = *data.get(i + offset)?;
        *data.get_mut(i)? = byte;
    }
    Some(len)
}

pub fn scan(wanted: Range, out: &mut [u8], mut read: impl FnMut(&mut [u8]) -> i64) -> Option<File> {
    let mut buf = [0; 8192];
    let (mut used, mut dropping) = (0, false);
    loop {
        let size = read(buf.get_mut(used..)?);
        match size {
            -4 => continue, // EINTR
            0 if !dropping => return mapping(buf.get(..used)?, wanted, out),
            n if n <= 0 => return None,
            _ => used += size as usize,
        }
        let data = buf.get_mut(..used)?;
        let mut offset = 0;
        while let Some(len) = data.get(offset..)?.iter().position(|&b| b == b'\n') {
            let text = data.get(offset..offset + len)?;
            if !dropping {
                if let Some(file) = mapping(text, wanted, out) {
                    return Some(file);
                }
            }
            dropping = false;
            offset += len + 1;
        }
        used = keep_tail(data, offset)?;
        if used == buf.len() {
            dropping = true;
            used = 0;
        }
    }
}

#[test]
fn split_escaped_name() {
    let mut chunks = b"0-1 r--p 0 08:01 42   /a\\012b\xff\n".chunks(3);
    let mut path = [0; 6];
    let file = scan((0, 1), &mut path, |buf| {
        let chunk = chunks.next().unwrap_or_default();
        buf[..chunk.len()].copy_from_slice(chunk);
        chunk.len() as i64
    });
    assert_eq!(file.map(|f| f.ino), Some(42));
    assert_eq!(&path, b"/a\nb\xff\0");
}
