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

fn open(path: &Path, flags: i32, mode: u32) -> i32 {
    let name = path.as_ptr() as i64;
    unsafe { raw(OPENAT, AT_FDCWD, name, flags.into(), mode.into(), 0, 0) as i32 }
}
fn stat(path: &Path) -> (i32, File) {
    // Both Linux ABIs start with st_dev and st_ino. Reserve the larger stat size.
    let mut st = [0u64; 18];
    let (name, buf) = (path.as_ptr() as i64, st.as_mut_ptr() as i64);
    let rc = unsafe { raw(FSTATAT, AT_FDCWD, name, buf, 0, 0, 0) };
    let [dev, ino, ..] = st;
    (rc as i32, File { dev, ino })
}

fn pick_file(rc: i32, root: Option<&File>, local: Option<&File>, file: File) -> i32 {
    match rc {
        _ if !cfg!(target_os = "linux") => 0,
        0 if root.is_some_and(|s| file.matches(s)) => 1,
        EPERM | EACCES if local.is_some_and(|s| file.matches(s)) => 2,
        _ => 0,
    }
}

pub(super) unsafe fn parse(path: Name) -> Option<(i32, (u64, u64))> {
    if !cfg!(target_os = "linux") || path.is_null() {
        return None;
    }
    maps::parse(CStr::from_ptr(path).to_bytes())
}

pub(super) fn resolve((pid, range): (i32, (u64, u64)), out: &mut Resolution) -> Option<()> {
    let path = &mut out.accessible;
    let mut digits = [0; 10];
    let pid = utils::decimal(u32::try_from(pid).ok()?, &mut digits);
    join(path, &[b"/proc/", pid, b"/maps"])?;
    let file = {
        let fd = sys::open(path, 0, 0).ok()?;
        maps::scan(range, &mut out.logical, |buf| fd.read(buf))?
    };
    let name = CStr::from_bytes_until_nul(&out.logical).ok()?;
    join(path, &[b"/proc/", pid, b"/root", name.to_bytes()])?;
    let (rc, root) = stat(path);
    let local = if matches!(rc, EPERM | EACCES) {
        let (rc, st) = stat(&out.logical);
        (rc == 0).then_some(st)
    } else {
        None
    };
    match pick_file(rc, Some(&root), local.as_ref(), file) {
        1 => (),
        2 => *path = out.logical,
        _ => return None,
    }
    Some(())
}

pub(super) unsafe fn open_backing(path: Name, flags: i32, mode: u32) -> i32 {
    if cfg!(target_os = "macos") {
        return -78;
    }
    let mut out = Resolution::EMPTY;
    let resolved = parse(path).and_then(|link| resolve(link, &mut out));
    if resolved.is_none() {
        return EACCES;
    }
    open(&out.accessible, flags, mode)
}
pub(super) unsafe fn fopen_map_files(path: Name, flags: Name) -> Ptr {
    if flags.is_null() || cfg!(target_os = "macos") {
        posix(if cfg!(target_os = "macos") {
            -78
        } else {
            -EINVAL
        });
        return null_mut();
    }
    let mode = CStr::from_ptr(flags).to_bytes();
    let has = |c| mode.contains(&c);
    let create = match (has(b'w'), has(b'a')) {
        (true, _) => 0o1100, // O_CREAT | O_TRUNC
        (_, true) => 0o2100, // O_CREAT | O_APPEND
        _ => 0,
    };
    let access = if has(b'+') { 2 } else { i32::from(create != 0) };
    let oflag = create | access | if has(b'e') { CLOEXEC } else { 0 };
    let fd = posix(open_backing(path, oflag, 0o666));
    if fd < 0 {
        return null_mut();
    }
    let fp = fdopen(fd, flags);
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
    assert!(unsafe { parse(core::ptr::null()) }.is_none());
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
        pick_file(rc, Some(&st), Some(&st), File { dev: 1, ino: want })
    };
    for dev in [1, 2] {
        assert_eq!(choose(0, dev, 42, 42), 1);
        for err in [EPERM, EACCES] {
            assert_eq!(choose(err, dev, 42, 42), 2)
        }
    }
    assert_eq!(choose(EACCES, 1, 43, 42), 0);
    assert_eq!(choose(-2, 1, 42, 42), 0);
    assert_eq!(choose(0, 1, 99, 0), 1);
    assert_eq!(choose(EPERM, 2, 99, 0), 0);
}
