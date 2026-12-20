/* SPDX-License-Identifier: MIT */
//! POSIX SHM mappings; Darwin `shm_open`/`fcntl` stay variadic.
use core::ffi::c_void;
use core::ptr;
const RDWR: i32 = 2;
const READ: i32 = 1;
const WRITE: i32 = 2;
const SHARED: i32 = 1;
#[cfg(target_os = "linux")] const CREATE: i32 = 0o100 | 0o200 | 0o2000000;
#[cfg(target_os = "linux")] const CLOEXEC: i32 = 0o2000000;
#[cfg(target_os = "macos")] const CREATE: i32 = 0o1000 | 0o4000;
#[cfg(target_os = "macos")] const CLOEXEC: i32 = 0;
extern "C" {
    fn shm_open(name: *const u8, flags: i32, ...) -> i32;
    fn shm_unlink(name: *const u8) -> i32;
    fn ftruncate(fd: i32, len: isize) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn close(fd: i32) -> i32;
    #[cfg(target_os = "macos")] fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    #[cfg(target_os = "linux")] fn __errno_location() -> *mut i32;
    #[cfg(target_os = "macos")] fn __error() -> *mut i32;
}
#[inline] pub(crate) unsafe fn host_errno() -> i32 {
    #[cfg(target_os = "linux")] return *__errno_location();
    #[cfg(target_os = "macos")] return *__error();
}
unsafe fn open_map(name: *const u8, size: usize, flags: i32, prot: i32, truncate: bool) -> Result<*mut u8, i32> {
    let fd = shm_open(name, flags, 0o600u32);
    if fd < 0 { return Err(-host_errno()); }
    #[cfg(target_os = "macos")]
    if fcntl(fd, 2, 1) < 0 { let rc = -host_errno(); close(fd); return Err(rc); }
    if truncate && ftruncate(fd, size as isize) != 0 { let rc = -host_errno(); close(fd); return Err(rc); }
    let p = mmap(ptr::null_mut(), size, prot, SHARED, fd, 0);
    let rc = if p as isize == -1 { -host_errno() } else { 0 };
    close(fd);
    if rc == 0 { Ok(p.cast()) } else { Err(rc) }
}
pub unsafe fn create(name: *const u8, size: usize) -> Result<*mut u8, i32> { open_map(name, size, RDWR | CREATE, READ | WRITE, true) }
pub unsafe fn map(name: *const u8, size: usize, writable: bool) -> Result<*mut u8, i32> {
    open_map(name, size, if writable { RDWR } else { 0 } | CLOEXEC, READ | if writable { WRITE } else { 0 }, false)
}
pub unsafe fn unmap(p: *mut u8, size: usize) { if !p.is_null() { munmap(p.cast(), size); } }
pub unsafe fn unlink(name: *const u8) { shm_unlink(name); }
/// Darwin SHM names are limited to 31 bytes. FNV-hash the session prefix and
/// use one tag per segment so long prefixes cannot fail with ENAMETOOLONG.
pub unsafe fn make_name(out: *mut u8, prefix: *const u8, tag: u8) -> i32 {
    let mut hash = 0xcbf29ce484222325u64;
    let mut n = 0;
    while n < 256 && *prefix.add(n) != 0 { hash = (hash ^ *prefix.add(n) as u64).wrapping_mul(0x100000001b3); n += 1; }
    if n == 256 { return -36; }
    const H: &[u8; 16] = b"0123456789abcdef";
    *out = b'/';
    for i in 0..16 { *out.add(1 + i) = H[((hash >> (60 - 4 * i)) & 15) as usize]; }
    *out.add(17) = tag; *out.add(18) = 0; 0
}
