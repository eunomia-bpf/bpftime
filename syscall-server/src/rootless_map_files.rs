// SPDX-License-Identifier: MIT
use super::*;
use maps::File;

type Path = [u8; 4096];
type Name = *const c_char;
#[repr(C)]
struct Resolution {
    logical: Path,
    accessible: Path,
}

unsafe extern "C" {
    #[link_name = "bpftime_perf_event_raw"]
    fn raw(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64;
    fn fdopen(fd: i32, flags: Name) -> Ptr;
    fn snprintf(buf: *mut u8, len: usize, fmt: Name, ...) -> i32;
}
const X86: bool = cfg!(target_arch = "x86_64");
const OPENAT: i64 = if X86 { 257 } else { 56 };
const FSTATAT: i64 = if X86 { 262 } else { 79 };
const READ: i64 = if X86 { 0 } else { 63 };
const CLOSE: i64 = if X86 { 3 } else { 57 };
const AT_FDCWD: i64 = -100;
const CLOEXEC: i32 = 0o2000000;
const EPERM: i32 = -1;
const EACCES: i32 = -13;

fn open(path: &Path, flags: i32, mode: u32) -> i32 {
    let name = path.as_ptr() as i64;
    unsafe { raw(OPENAT, AT_FDCWD, name, flags.into(), mode.into(), 0, 0) as i32 }
}
fn close(fd: i32) {
    unsafe {
        raw(CLOSE, fd.into(), 0, 0, 0, 0, 0);
    }
}
fn stat(path: &Path) -> (i32, File) {
    // Both Linux ABIs start with st_dev and st_ino. Reserve the larger stat size.
    let mut st = [0u64; 18];
    let (name, buf) = (path.as_ptr() as i64, st.as_mut_ptr() as i64);
    let rc = unsafe { raw(FSTATAT, AT_FDCWD, name, buf, 0, 0, 0) };
    let [dev, ino, ..] = st;
    (rc as i32, File { dev, ino })
}

#[no_mangle]
extern "C" fn bpftime_pick_file(
    rc: i32,
    root: Option<&File>,
    local: Option<&File>,
    file: File,
) -> i32 {
    match rc {
        _ if !cfg!(target_os = "linux") => 0,
        0 if root.is_some_and(|s| file.matches(s)) => 1,
        EPERM | EACCES if local.is_some_and(|s| file.matches(s)) => 2,
        _ => 0,
    }
}

unsafe fn parse(path: Name) -> Option<(i32, (u64, u64))> {
    if !cfg!(target_os = "linux") || path.is_null() {
        return None;
    }
    maps::parse(CStr::from_ptr(path).to_bytes())
}
#[no_mangle]
unsafe extern "C" fn parse_map_files_path(
    path: Name,
    pid: &mut i32,
    start: &mut u64,
    end: &mut u64,
) -> bool {
    let Some(link) = parse(path) else {
        return false;
    };
    (*pid, (*start, *end)) = link;
    true
}

fn resolve((pid, range): (i32, (u64, u64)), out: &mut Resolution) -> Option<()> {
    let path = &mut out.accessible;
    let (dst, len) = (path.as_mut_ptr(), path.len());
    unsafe {
        snprintf(dst, len, c"/proc/%d/maps".as_ptr(), pid);
    }
    let fd = open(path, CLOEXEC, 0);
    if fd < 0 {
        return None;
    }
    let file = maps::scan(range, &mut out.logical, |buf| {
        let ptr = buf.as_mut_ptr() as i64;
        unsafe { raw(READ, fd.into(), ptr, buf.len() as i64, 0, 0, 0) }
    });
    close(fd);
    let file = file?;
    let root = c"/proc/%d/root%s".as_ptr();
    let n = unsafe { snprintf(dst, len, root, pid, out.logical.as_ptr()) };
    if n as usize >= path.len() {
        return None;
    }
    let (rc, root) = stat(path);
    let local = if matches!(rc, EPERM | EACCES) {
        let (rc, st) = stat(&out.logical);
        (rc == 0).then_some(st)
    } else {
        None
    };
    match bpftime_pick_file(rc, Some(&root), local.as_ref(), file) {
        1 => (),
        2 => *path = out.logical,
        _ => return None,
    }
    Some(())
}

#[no_mangle]
unsafe extern "C" fn bpftime_resolve_file(path: Name, out: &mut Resolution) -> bool {
    parse(path).and_then(|link| resolve(link, out)).is_some()
}
#[no_mangle]
unsafe extern "C" fn open_map_files(path: Name, flags: i32, mode: u32) -> i32 {
    if cfg!(target_os = "macos") {
        return posix(-78);
    }
    let mut out = Resolution {
        logical: [0; 4096],
        accessible: [0; 4096],
    };
    if !bpftime_resolve_file(path, &mut out) {
        return posix(EACCES);
    }
    posix(open(&out.accessible, flags, mode))
}
#[no_mangle]
unsafe extern "C" fn fopen_map_files(path: Name, flags: Name) -> Ptr {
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
    let fd = open_map_files(path, oflag, 0o666);
    if fd < 0 {
        return null_mut();
    }
    let fp = fdopen(fd, flags);
    if fp.is_null() {
        close(fd);
    }
    fp
}
