// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
#[cfg(target_os = "linux")]
use super::{helpers::X86, raw};
#[cfg(target_os = "macos")]
extern "C" {
    fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub fn close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}

// The supported Linux and Darwin ABIs are all LP64.
pub unsafe fn mapping_info(fd: i32) -> Option<(usize, u64, u64)> {
    let mut stat = [0i64; 18];
    #[cfg(target_os = "macos")]
    let (rc, size) = (fstat(fd, stat.as_mut_ptr()), 12);
    #[cfg(target_os = "linux")]
    let (rc, size) = {
        let args = [fd as usize, stat.as_mut_ptr() as usize, 0, 0, 0, 0];
        (raw(if X86 { 5 } else { 80 }, args), 6) // fstat
    };
    return_if!(rc != 0, None);
    Some((
        usize::try_from(stat[size]).ok()?,
        stat[0] as u64,
        stat[1] as u64,
    ))
}

/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
pub unsafe fn map(
    fd: i32,
    create: usize,
    min: usize,
    prot: i32,
) -> Result<(*mut u8, usize, u64, u64), i32> {
    return_if!(fd < 0, Err(-1));
    let sized = create == 0 || (create >= min && ftruncate(fd, create as i64) == 0);
    // Only a confirmed bad size is stale. Never replace a live segment
    // because fstat or mmap failed (e.g. under memory pressure).
    let result = match sized.then(|| mapping_info(fd)).flatten() {
        None => Err(-1),
        Some((bytes, ..)) if bytes == 0 || bytes < min.max(create) => Err(-2),
        Some((bytes, dev, ino)) => {
            // Darwin may round a newly truncated segment up to a full page.
            #[cfg(target_os = "macos")]
            let p = mmap(core::ptr::null_mut(), bytes, prot, 1, fd, 0);
            #[cfg(target_os = "linux")]
            let p = {
                let args = [0, bytes, prot as usize, 1, fd as usize, 0]; // MAP_SHARED
                raw(if X86 { 9 } else { 222 }, args) as *mut u8
            };
            (!p.is_null() && (p as usize) < (-4095isize) as usize)
                .then_some((p, bytes, dev, ino))
                .ok_or(-1)
        }
    };
    close(fd);
    result
}
#[test]
fn reject_unsized_shm_before_mapping() -> Result<(), i32> {
    extern "C" {
        fn dup(fd: i32) -> i32;
    }
    let mut buf = *b"/bpftime-00000000\0";
    let pid = crate::ffi::local_pid();
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    unsafe {
        let name = &buf[..buf.len() - 1];
        let (fd, _) = crate::shm::session::acquire(name, 0);
        assert!(fd >= 0);
        #[cfg(target_os = "linux")]
        let (ro, _) = crate::shm::session::acquire(name, 3);
        assert!(crate::ffi::bpftime_rs_shm_remove(buf.as_ptr().cast()));
        assert_eq!(map(dup(fd), 0, 1, 3), Err(-2));
        assert_eq!(map(-1, 0, 1, 3), Err(-1));
        let (p, len, ..) = map(dup(fd), 4096, 1, 3)?;
        assert!(len >= 4096);
        #[cfg(target_os = "linux")]
        {
            // A writable shared mapping must fail on a read-only descriptor.
            const FCNTL: usize = if cfg!(target_arch = "x86_64") { 72 } else { 25 };
            const F_GETFD: usize = 1;
            const F_DUPFD_CLOEXEC: usize = 1030;
            let fcntl = |fd: i32, cmd, arg| super::raw(FCNTL, [fd as usize, cmd, arg, 0, 0, 0]);
            // Avoid immediate reuse of the closed fd by parallel tests.
            let high = fcntl(ro, F_DUPFD_CLOEXEC, 128) as i32;
            close(ro);
            assert_eq!(mapping_info(high).map(|m| m.0), Some(len));
            assert_eq!(map(high, 0, 1, 3), Err(-1));
            assert_eq!(fcntl(high, F_GETFD, 0), -(super::EBADF as isize));
        }
        assert_eq!(map(fd, 0, len + 1, 3), Err(-2));
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
        munmap(p, len);
    }
    Ok(())
}
#[cfg(target_os = "linux")]
mod linux {
    use super::super::helpers::at;
    use super::{raw, X86};
    use core::ffi::CStr;
    pub fn open(path: &CStr, flags: usize, mode: usize) -> isize {
        unsafe { at(if X86 { 257 } else { 56 }, path, flags | 0o2000000, mode) }
    }
    pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
        // O_NOFOLLOW matches shm_open. open() always supplies O_CLOEXEC.
        let nofollow = if cfg!(target_arch = "aarch64") {
            0o100000
        } else {
            0o400000
        };
        let flags = if create { 0o302 } else { 2 * usize::from(!ro) };
        open(path, flags | nofollow, 0o600) as i32
    }
    pub fn unlink(path: &CStr) -> i32 {
        unsafe { at(if X86 { 263 } else { 35 }, path, 0, 0) as i32 }
    }
    // Raw calls return negative errors without changing the host TLS,
    // including when mapping a short or unavailable segment at startup.
    pub unsafe fn ftruncate(fd: i32, len: i64) -> isize {
        let nr = if X86 { 77 } else { 46 };
        raw(nr, [fd as usize, len as usize, 0, 0, 0, 0])
    }
    pub unsafe fn munmap(p: *mut u8, len: usize) {
        raw(if X86 { 11 } else { 215 }, [p as usize, len, 0, 0, 0, 0]);
    }
    pub fn close(fd: i32) -> i32 {
        unsafe { raw(if X86 { 3 } else { 57 }, [fd as usize, 0, 0, 0, 0, 0]) as i32 }
    }
    const FLOCK: usize = if X86 { 73 } else { 32 };
    // EPERM still denotes a live PID. Only ESRCH permits reclamation.
    pub fn dead(pid: i32) -> bool {
        unsafe { raw(if X86 { 62 } else { 129 }, [pid as usize, 0, 0, 0, 0, 0]) == -3 }
    }
    pub fn lock(name: &[u8], reader: bool) -> i32 {
        flock(name, if reader { 1 | 4 } else { 2 })
    }
    pub const TRY_EXCLUSIVE: usize = 2 | 4; // LOCK_EX | LOCK_NB
    pub fn flock(name: &[u8], op: usize) -> i32 {
        let path = crate::shm::session::lock_path(name.strip_prefix(b"/").unwrap_or(name));
        let path = some_or_return!(CStr::from_bytes_until_nul(&path).ok(), -1);
        let fd = open(path, 0o102, 0o666);
        return_if!(fd < 0, -1);
        unsafe {
            raw(if X86 { 91 } else { 52 }, [fd as usize, 0o666, 0, 0, 0, 0]);
            loop {
                match raw(FLOCK, [fd as usize, op, 0, 0, 0, 0]) {
                    0 => return fd as i32,
                    -4 if op == 2 => continue,
                    _ => break,
                }
            }
        }
        unlock(fd as i32);
        -1
    }
    pub fn unlock(fd: i32) {
        return_if!(fd < 0);
        unsafe { raw(FLOCK, [fd as usize, 8, 0, 0, 0, 0]) };
        close(fd);
    }
}
#[cfg(target_os = "linux")]
pub use linux::*;
#[cfg(target_os = "macos")]
pub fn dead(pid: i32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    unsafe { kill(pid, 0) < 0 && *super::errno() == 3 }
}
#[cfg(target_os = "macos")]
pub fn segment(path: &core::ffi::CStr, create: bool, ro: bool) -> i32 {
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn shm_open(path: *const u8, flags: i32, ...) -> i32;
    }
    let flags = if create { 0xa02 } else { 2 * usize::from(!ro) };
    unsafe {
        let fd = shm_open(path.as_ptr().cast(), flags as i32, 0o600u32);
        if fd < 0 {
            -*super::errno()
        } else if fcntl(fd, 2, 1i32) < 0 {
            let e = -*super::errno();
            close(fd);
            e
        } else {
            fd
        }
    }
}
#[cfg(target_os = "macos")]
pub fn unlink(path: &core::ffi::CStr) -> i32 {
    extern "C" {
        fn shm_unlink(path: *const u8) -> i32;
    }
    unsafe { shm_unlink(path.as_ptr().cast()) }
}
