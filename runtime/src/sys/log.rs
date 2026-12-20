// SPDX-License-Identifier: MIT
use core::ffi::{c_char, CStr};
#[repr(C)]
struct IoVec(*const u8, usize);
extern "C" {
    fn mkdir(path: *const u8, mode: u32) -> i32;
    fn bpftime_host_open_log(path: *const c_char) -> i32;
    #[cfg_attr(
        all(target_os = "linux", target_pointer_width = "32"),
        link_name = "lseek64"
    )]
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    fn writev(fd: i32, p: *const IoVec, n: i32) -> isize;
    fn bpftime_host_lock_log(fd: i32, path: *const c_char) -> i64;
    fn bpftime_host_unlock_log(fd: i32);
    fn close(fd: i32) -> i32;
    fn rename(from: *const c_char, to: *const c_char) -> i32;
}
pub fn create(path: &mut [u8]) -> i32 {
    for i in 1..path.len() {
        if path[i] == 0 {
            break;
        }
        if path[i] == b'/' {
            path[i] = 0;
            unsafe { mkdir(path.as_ptr(), 0o755) };
            path[i] = b'/';
        }
    }
    CStr::from_bytes_until_nul(path).map_or(-1, |p| unsafe { bpftime_host_open_log(p.as_ptr()) })
}
pub fn rotate(paths: &crate::logger::Paths) -> bool {
    let [Ok(base), Ok(a), Ok(b)] = paths.each_ref().map(|p| CStr::from_bytes_until_nul(p)) else {
        return false;
    };
    unsafe {
        rename(a.as_ptr(), b.as_ptr());
        rename(base.as_ptr(), a.as_ptr()) == 0
    }
}
pub fn end(fd: i32) -> i64 {
    unsafe { lseek(fd, 0, 2) }
}
pub fn disable(fd: i32) -> i32 {
    unsafe { close(fd) };
    -1
}
pub fn write(mut fd: i32, paths: &mut crate::logger::Paths, head: &[u8], msg: &[u8]) -> i32 {
    // Serialize the size check, append and rename on the active inode. A
    // replacement segment must be locked again before its first append.
    // Allow a stale descriptor, a full segment, then the fresh segment.
    for _ in 0..3 {
        if fd < 0 {
            fd = create(&mut paths[0]);
            if fd < 0 {
                return -1;
            }
        }
        let Ok(path) = CStr::from_bytes_until_nul(&paths[0]) else {
            return fd;
        };
        let size = unsafe { bpftime_host_lock_log(fd, path.as_ptr()) };
        if size == -1 {
            return fd;
        }
        if size >= 0 {
            if size < (crate::logger::CAP - head.len() - msg.len()) as i64 {
                let out = crate::logger::write(fd, paths, head, msg);
                if out >= 0 {
                    unsafe { bpftime_host_unlock_log(out) };
                }
                return out;
            }
            let rotated = rotate(paths);
            unsafe { bpftime_host_unlock_log(fd) };
            if !rotated {
                return fd;
            }
        }
        fd = disable(fd);
    }
    fd
}

pub fn put(fd: i32, head: &[u8], msg: &[u8], _off: i64) -> i32 {
    let iov = [head, msg, b"\n"].map(|s| IoVec(s.as_ptr(), s.len()));
    // Never roll back an append, even on a short write. The next record
    // can retry the same sink without discarding another writer's data.
    unsafe { writev(fd, iov.as_ptr(), 3) };
    fd
}
