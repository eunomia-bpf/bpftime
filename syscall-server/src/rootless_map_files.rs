// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
type File = [u64; 3];

const EPERM: i32 = -1;
pub(super) const EACCES: i32 = -13;

fn pick_file(
    f: File,
    root: Result<File, i32>,
    local_stat: impl FnOnce() -> Option<File>,
) -> Option<bool> {
    let local = matches!(root, Err(EPERM | EACCES));
    let st = if local { local_stat()? } else { root.ok()? };
    // A known inode takes precedence across mount namespaces.
    return_if!(f[0] != 0, (st[0] == f[0]).then_some(local));
    (st[1..] == f[1..]).then_some(local)
}

// Keep the logical name for readlink and probes, and the accessible path for open/stat.
pub(super) fn resolve(
    (pid, range): maps::Link,
    [logical, path]: &mut [Path; 2],
) -> Option<(&CStr, &CStr)> {
    let mut digits = core::fmt::NumBuffer::new();
    let pid = utils::decimal(u32::try_from(pid).ok()?, &mut digits);
    let base = join(path, &[b"/proc/", pid])?;
    append(path, base, b"/maps")?;
    let file = {
        let fd = open_cstr(cstr(path)?, 0, 0).ok()?;
        maps::scan_range(range, logical, |buf| fd.read(buf).unwrap_or(0))?
    };
    let name = cstr(logical)?;
    join(path.get_mut(base..)?, &[b"/root", name.to_bytes()])?;
    let stat = |p| Stat::path(p, 0).map(|s| bpftime_attach_common::linux::stat_id(&s.0));
    let root = cstr(path)?;
    let local = pick_file(file, stat(root), || stat(name).ok())?;
    Some((name, if local { name } else { root }))
}

pub(super) fn open_backing(link: maps::Link, flags: i32, mode: u32) -> i32 {
    let mut buf = [[0; 4096]; 2];
    let (_, path) = some_or_return!(resolve(link, &mut buf), EACCES);
    io(Io::Open(path, flags.into(), mode.into())) as i32
}

#[cfg(target_os = "linux")]
#[test]
fn exact_links_and_file_identity() {
    assert_eq!(
        maps::parse_map_file(b"/proc/1234/map_files/7f0000-7f1000", getpid()),
        Some((1234, (0x7f0000, 0x7f1000)))
    );
    assert!(maps::parse_map_file(b"/proc/1/map_files/0-1", getpid()).is_some());
    for s in [
        "",
        "/proc/0/map_files/1-2",
        "/proc/1/map_files/2-1",
        "/proc/1/map_files/1-1",
        "/proc/1/map_files/1-2/trailer",
        "/proc/abc/map_files/1-2",
        "/proc/1/maps/1-2",
    ] {
        assert!(maps::parse_map_file(s.as_bytes(), getpid()).is_none());
    }
    let choose = |rc, dev, ino, want| {
        let st = [ino, dev, 0];
        let root = if rc == 0 { Ok(st) } else { Err(rc) };
        pick_file([want, 1, 0], root, || Some(st))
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
