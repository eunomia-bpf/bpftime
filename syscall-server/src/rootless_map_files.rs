// SPDX-License-Identifier: MIT
use super::*;
use maps::File;

#[repr(C)]
pub(super) struct Resolution {
    pub logical: Path,
    pub accessible: Path,
}

impl Resolution {
    pub const EMPTY: Self = Self {
        logical: [0; 4096],
        accessible: [0; 4096],
    };
}

unsafe extern "C" {
    fn fdopen(fd: i32, flags: Name) -> Ptr;
}
const EPERM: i32 = -1;
const EACCES: i32 = -13;

fn stat(path: &Path) -> Result<File, i32> {
    let [dev, ino, ..] = Stat::path(cstr(path).ok_or(-EINVAL)?, 0)?.0;
    Ok(File { dev, ino })
}

#[forbid(unsafe_code)]
fn pick_file(
    file: File,
    root: Result<File, i32>,
    local: impl FnOnce() -> Option<File>,
) -> Option<bool> {
    match root {
        Ok(st) if file.matches(&st) => Some(false),
        Err(EPERM | EACCES) => file.matches(&local()?).then_some(true),
        _ => None,
    }
}

pub(super) fn resolve((pid, range): maps::Link, out: &mut Resolution) -> Option<()> {
    let path = &mut out.accessible;
    let mut digits = [0; 10];
    let pid = utils::decimal(u32::try_from(pid).ok()?, &mut digits);
    join(path, &[b"/proc/", pid, b"/maps"])?;
    let file = {
        let fd = open_cstr(cstr(path)?, 0, 0).ok()?;
        maps::scan(range, &mut out.logical, |buf| {
            utils::read(&fd, buf).unwrap_or(0)
        })?
    };
    let name = cstr(&out.logical)?;
    join(path, &[b"/proc/", pid, b"/root", name.to_bytes()])?;
    if pick_file(file, stat(path), || stat(&out.logical).ok())? {
        *path = out.logical;
    }
    Some(())
}

#[forbid(unsafe_code)]
pub(super) fn open_backing(link: maps::Link, flags: i32, mode: u32) -> i32 {
    let mut out = Resolution::EMPTY;
    if resolve(link, &mut out).is_none() {
        return EACCES;
    }
    cstr(&out.accessible).map_or(-EINVAL, |name| {
        io(Io::Open(name, flags.into(), mode.into())) as i32
    })
}
#[forbid(unsafe_code)]
pub(super) fn fopen_mode(mode: &CStr) -> (&CStr, i32) {
    let mut create = 0;
    let mut flags = 0;
    for byte in mode.to_bytes() {
        match byte {
            b'w' => create = 0o1100,                // O_CREAT | O_TRUNC
            b'a' if create == 0 => create = 0o2100, // O_CREAT | O_APPEND
            b'+' => flags |= 2,                     // O_RDWR
            b'e' => flags |= CLOEXEC,
            _ => {}
        }
    }
    if create != 0 && flags & 2 == 0 {
        flags |= 1; // O_WRONLY
    }
    (mode, create | flags)
}

pub(super) fn fopen_map_files(link: maps::Link, mode: Option<(&CStr, i32)>) -> Ptr {
    let Some((flags, oflag)) = mode else {
        posix(-EINVAL);
        return null_mut();
    };
    let fd = posix(open_backing(link, oflag, 0o666));
    if fd < 0 {
        return null_mut();
    }
    let fp = unsafe { fdopen(fd, flags.as_ptr()) };
    if fp.is_null() {
        drop(Fd(fd.into()));
    }
    fp
}

#[cfg(target_os = "linux")]
#[test]
fn exact_links_and_file_identity() {
    assert_eq!(
        maps::parse(b"/proc/1234/map_files/7f0000-7f1000"),
        Some((1234, (0x7f0000, 0x7f1000)))
    );
    assert!(maps::parse(b"/proc/1/map_files/0-1").is_some());
    for s in [
        "",
        "/proc/0/map_files/1-2",
        "/proc/1/map_files/2-1",
        "/proc/1/map_files/1-1",
        "/proc/1/map_files/1-2/trailer",
        "/proc/abc/map_files/1-2",
        "/proc/1/maps/1-2",
    ] {
        assert!(maps::parse(s.as_bytes()).is_none());
    }
    let choose = |rc, dev, ino, want| {
        let st = File { dev, ino };
        let root = if rc == 0 { Ok(st) } else { Err(rc) };
        pick_file(File { dev: 1, ino: want }, root, || Some(File { dev, ino }))
    };
    for dev in [1, 2] {
        assert_eq!(choose(0, dev, 42, 42), Some(false));
        for err in [EPERM, EACCES] {
            assert_eq!(choose(err, dev, 42, 42), Some(true))
        }
    }
    assert_eq!(choose(EACCES, 1, 43, 42), None);
    assert_eq!(choose(-2, 1, 42, 42), None);
    assert_eq!(choose(0, 1, 99, 0), Some(false));
    assert_eq!(choose(EPERM, 2, 99, 0), None);
}
