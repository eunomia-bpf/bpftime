// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
#[cfg(target_os = "macos")]
extern "C" {
    #[cfg_attr(target_pointer_width = "32", link_name = "ftruncate64")]
    fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub fn close(fd: i32) -> i32;
    #[cfg_attr(target_pointer_width = "32", link_name = "mmap64")]
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}

// Only the known LP64 ABIs can use these native stat offsets. Other
// Linux targets use the end offset of this private, soon-to-close fd.
unsafe fn mapping_size(fd: i32) -> Option<usize> {
    if !cfg!(all(
        target_pointer_width = "64",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )
    )) {
        extern "C" {
            #[cfg_attr(target_pointer_width = "32", link_name = "lseek64")]
            fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
        }
        return usize::try_from(lseek(fd, 0, 2)).ok();
    }
    let mut stat = [0i64; 18];
    let size = if cfg!(target_os = "macos") { 12 } else { 6 };
    if fstat(fd, stat.as_mut_ptr()) == 0 {
        usize::try_from(stat[size]).ok()
    } else {
        None
    }
}

/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
pub unsafe fn map(fd: i32, create: usize, min: usize, prot: i32) -> Result<(*mut u8, usize), i32> {
    if fd < 0 {
        return Err(-1);
    }
    let sized = create == 0 || (create >= min && ftruncate(fd, create as i64) == 0);
    // Only a confirmed bad size is stale. Never replace a live segment
    // because fstat or mmap failed (e.g. under memory pressure).
    let result = match sized.then(|| mapping_size(fd)).flatten() {
        None => Err(-1),
        Some(bytes) if bytes == 0 || bytes < min.max(create) => Err(-2),
        Some(bytes) => {
            // Darwin may round a newly truncated segment up to a full page.
            #[cfg(target_os = "macos")]
            let p = mmap(core::ptr::null_mut(), bytes, prot, 1, fd, 0);
            #[cfg(target_os = "linux")]
            let p = shared(fd, bytes, prot);
            if p.is_null() || p as usize >= (-4095isize) as usize {
                Err(-1)
            } else {
                Ok((p, bytes))
            }
        }
    };
    close(fd);
    result
}

#[test]
fn reject_unsized_shm_before_mapping() {
    extern "C" {
        fn dup(fd: i32) -> i32;
        fn getpid() -> i32;
    }
    use core::ffi::CStr;
    let mut buf = *b"/bpftime-00000000\0";
    let pid = unsafe { getpid() };
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    unsafe {
        let (fd, _) =
            crate::shm::session::acquire(CStr::from_bytes_with_nul(&buf).unwrap().to_bytes(), 0);
        assert!(fd >= 0);
        assert!(crate::ffi::bpftime_rs_shm_remove(buf.as_ptr().cast()));
        assert_eq!(map(dup(fd), 0, 1, 3), Err(-2));
        assert_eq!(map(-1, 0, 1, 3), Err(-1));
        let (p, len) = map(dup(fd), 4096, 1, 3).unwrap();
        assert!(len >= 4096);
        assert_eq!(map(fd, 0, len + 1, 3), Err(-2));
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
        munmap(p, len);
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::super::raw;
    use core::ffi::CStr;
    const X86: bool = cfg!(target_arch = "x86_64");
    pub fn open(path: &CStr, flags: usize, mode: usize) -> isize {
        let args = [
            (-100isize) as usize,
            path.as_ptr() as usize,
            flags | 0o2000000,
            mode,
            0,
            0,
        ];
        unsafe { raw(if X86 { 257 } else { 56 }, args) }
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
        let args = [(-100isize) as usize, path.as_ptr() as usize, 0, 0, 0, 0];
        unsafe { raw(if X86 { 263 } else { 35 }, args) as i32 }
    }
    // Raw calls return negative errors without changing the host TLS,
    // including when mapping a short or unavailable segment at startup.
    pub unsafe fn ftruncate(fd: i32, len: i64) -> isize {
        let nr = if X86 { 77 } else { 46 };
        raw(nr, [fd as usize, len as usize, 0, 0, 0, 0])
    }
    pub unsafe fn fstat(fd: i32, stat: *mut i64) -> isize {
        let nr = if X86 { 5 } else { 80 };
        raw(nr, [fd as usize, stat as usize, 0, 0, 0, 0])
    }
    pub unsafe fn shared(fd: i32, len: usize, prot: i32) -> *mut u8 {
        let args = [0, len, prot as usize, 1, fd as usize, 0]; // MAP_SHARED
        raw(if X86 { 9 } else { 222 }, args) as *mut u8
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
    pub fn lock(path: &[u8; 256], reader: bool) -> i32 {
        unsafe {
            let Ok(path) = CStr::from_bytes_until_nul(path) else {
                return -1;
            };
            let fd = open(path, 0o102, 0o666);
            if fd < 0 {
                return -1;
            }
            raw(if X86 { 91 } else { 52 }, [fd as usize, 0o666, 0, 0, 0, 0]);
            // Readers never wait behind a server (LOCK_SH | LOCK_NB).
            let op = if reader { 1 | 4 } else { 2 };
            loop {
                match raw(FLOCK, [fd as usize, op, 0, 0, 0, 0]) {
                    0 => return fd as i32,
                    -4 if !reader => continue,
                    _ => {
                        unlock(fd as i32);
                        return -1;
                    }
                }
            }
        }
    }
    pub fn unlock(fd: i32) {
        if fd >= 0 {
            unsafe {
                raw(FLOCK, [fd as usize, 8, 0, 0, 0, 0]);
                close(fd);
            }
        }
    }
}
#[cfg(target_os = "linux")]
pub use linux::*;
#[cfg(target_os = "macos")]
pub fn dead(pid: i32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
        fn __error() -> *const i32;
    }
    unsafe { kill(pid, 0) < 0 && *__error() == 3 }
}

#[cfg(target_os = "macos")]
pub fn segment(path: &core::ffi::CStr, create: bool, ro: bool) -> i32 {
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn shm_open(path: *const u8, flags: i32, ...) -> i32;
        fn __error() -> *const i32;
    }
    let flags = if create { 0xa02 } else { 2 * usize::from(!ro) };
    unsafe {
        let fd = shm_open(path.as_ptr().cast(), flags as i32, 0o600u32);
        if fd < 0 {
            -*__error()
        } else if fcntl(fd, 2, 1i32) < 0 {
            let e = -*__error();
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
