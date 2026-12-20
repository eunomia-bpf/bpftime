// SPDX-License-Identifier: MIT
use core::ffi::{c_char, CStr};
#[repr(C)]
struct IoVec(*const u8, usize);
extern "C" {
    fn mkdir(path: *const u8, mode: u32) -> i32;
    fn open(path: *const c_char, flags: i32, ...) -> i32;
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    fn pwritev(fd: i32, p: *const IoVec, n: i32, off: i64) -> isize;
    fn flock(fd: i32, op: i32) -> i32;
    fn close(fd: i32) -> i32;
    fn rename(from: *const c_char, to: *const c_char) -> i32;
}
pub fn create(path: &mut [u8]) -> i32 {
    // O_WRONLY | O_CREAT | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x1000305;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    const FLAGS: i32 = 0o2104101;
    #[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
    const FLAGS: i32 = 0o2404101;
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
    CStr::from_bytes_until_nul(path).map_or(-1, |p| unsafe { open(p.as_ptr(), FLAGS, 0o666u32) })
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
pub fn try_end(fd: i32) -> Option<i64> {
    // LOCK_EX | LOCK_NB on the log itself. Contention drops this record.
    unsafe { (flock(fd, 2 | 4) == 0).then(|| lseek(fd, 0, 2)) }
}
pub fn disable(fd: i32) -> i32 {
    unsafe { close(fd) };
    -1
}
pub fn put(fd: i32, head: &[u8], msg: &[u8], off: i64) -> i32 {
    let iov = [head, msg, b"\n"].map(|s| IoVec(s.as_ptr(), s.len()));
    let len = (head.len() + msg.len() + 1) as isize;
    if unsafe { pwritev(fd, iov.as_ptr(), 3, off) == len && flock(fd, 8) == 0 } {
        fd
    } else {
        disable(fd)
    }
}
