// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::linux::OwnedFd;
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

fn pick_file(
    f: File,
    root: Result<File, i32>,
    local: impl FnOnce() -> Option<File>,
) -> Option<bool> {
    let same = |st: File| match f.ino {
        0 => st.dev == f.dev,
        ino => ino == st.ino,
    };
    match root {
        Ok(st) => same(st).then_some(false),
        Err(EPERM | EACCES) => same(local()?).then_some(true),
        _ => None,
    }
}

pub(super) fn resolve((pid, range): maps::Link, out: &mut Resolution) -> Option<()> {
    let path = &mut out.accessible;
    let mut digits = core::fmt::NumBuffer::new();
    let pid = utils::decimal(u32::try_from(pid).ok()?, &mut digits);
    let base = join(path, &[b"/proc/", pid])?;
    append(path, base, b"/maps")?;
    let file = {
        let fd = open_cstr(cstr(path)?, 0, 0).ok()?;
        maps::scan(range, &mut out.logical, |buf| fd.read(buf).unwrap_or(0))?
    };
    let name = cstr(&out.logical)?;
    join(path.get_mut(base..)?, &[b"/root", name.to_bytes()])?;
    if pick_file(file, stat(path), || stat(&out.logical).ok())? {
        *path = out.logical;
    }
    Some(())
}

pub(super) fn open_backing(link: maps::Link, flags: i32, mode: u32) -> i32 {
    let mut out = Resolution::EMPTY;
    return_if!(resolve(link, &mut out).is_none(), EACCES);
    let name = some_or_return!(cstr(&out.accessible), -EINVAL);
    io(Io::Open(name, flags.into(), mode.into())) as i32
}
pub(super) fn fopen_mode(mode: &CStr) -> (&CStr, i32) {
    let (mut create, mut flags) = (0, 0);
    for byte in mode.to_bytes() {
        match byte {
            b'w' => create = 0o1100,                // O_CREAT | O_TRUNC
            b'a' if create == 0 => create = 0o2100, // O_CREAT | O_APPEND
            b'+' => flags |= 2,                     // O_RDWR
            b'e' => flags |= CLOEXEC,
            _ => {}
        }
    }
    let write_only = create != 0 && flags & 2 == 0;
    (mode, create | flags | i32::from(write_only))
}

pub(super) fn fopen_map_files(link: maps::Link, mode: Option<(&CStr, i32)>) -> Ptr {
    let (flags, oflag) = some_or_return!(mode, {
        posix(-EINVAL);
        null_mut()
    });
    let rc = posix(open_backing(link, oflag, 0o666));
    // fdopen assumes ownership only on success.
    let fd = some_or_return!(unsafe { OwnedFd::from_raw(rc) }, null_mut());
    let fp = unsafe { fdopen(fd.as_raw(), flags.as_ptr()) };
    if !fp.is_null() {
        fd.into_raw();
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
