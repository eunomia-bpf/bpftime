// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::sys::log;
pub type Paths = [[u8; 4096]; 3];

pub fn setup(target: &[u8], home: Option<&[u8]>, paths: &mut Paths) -> i32 {
    let (home, tail) = match (target, home) {
        (b"", _) => return -1,
        (b"console", _) => return -2,
        ([b'~', b'/', ..], Some(dir)) if !dir.is_empty() => (dir, &target[1..]),
        ([b'~', ..], _) => return -1,
        _ => (&[][..], target),
    };
    if home.len().saturating_add(tail.len()) > 4093 || tail.contains(&0) {
        return -1;
    }
    for (path, suffix) in paths.iter_mut().zip([*b"\0\0\0", *b".1\0", *b".2\0"]) {
        for (out, b) in path.iter_mut().zip(home.iter().chain(tail).chain(&suffix)) {
            *out = *b;
        }
    }
    log::create(&mut paths[0])
}

pub const CAP: usize = 5 << 20;
pub fn write(mut fd: i32, paths: &mut Paths, header: &[u8], msg: &[u8]) -> i32 {
    for rotated in [false, true] {
        let Some(end) = log::try_end(fd) else {
            return fd;
        };
        if end < 0 || end > CAP as i64 {
            return log::disable(fd);
        }
        if end as usize + header.len() + msg.len() < CAP {
            return log::put(fd, header, msg, end);
        }
        if rotated || !log::rotate(paths) {
            return log::disable(fd);
        }
        log::disable(fd);
        fd = log::create(&mut paths[0]);
    }
    fd
}
