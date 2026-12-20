// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
use core::ptr;

pub const CLOEXEC: i32 = if cfg!(target_os = "macos") {
    0x1000000
} else {
    0o2000000
};
// O_CREAT | O_EXCL | O_RDWR
pub const CREATE: i32 = CLOEXEC
    | if cfg!(target_os = "macos") {
        0xa02
    } else {
        0o302
    };

extern "C" {
    fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "fstat$INODE64"
    )]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    pub fn shm_open(name: *const u8, flags: i32, ...) -> i32;
    pub fn shm_unlink(name: *const u8) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub fn close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}

/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
pub unsafe fn map(fd: i32, create: usize, min: usize, prot: i32) -> Result<(*mut u8, usize), i32> {
    if fd < 0 {
        return Err(-1);
    }
    // LP64 stat is at most 144 bytes on supported Linux and Darwin ABIs.
    let mut stat = [0i64; 18];
    let size = if cfg!(target_os = "macos") { 12 } else { 6 };
    let sized = create == 0 || (create >= min && ftruncate(fd, create as i64) == 0);
    // Only a confirmed bad size is stale. Never replace a live segment
    // because fstat or mmap failed (e.g. under memory pressure).
    let result = if !sized || fstat(fd, stat.as_mut_ptr()) != 0 {
        Err(-1)
    } else if stat[size] <= 0 || (stat[size] as usize) < min.max(create) {
        Err(-2)
    } else {
        // Darwin may round a newly truncated segment up to a full page.
        let bytes = stat[size] as usize;
        let p = mmap(ptr::null_mut(), bytes, prot, 1, fd, 0); // MAP_SHARED
        if p.is_null() || p as usize == usize::MAX {
            Err(-1)
        } else {
            Ok((p, bytes))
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
    let mut buf = *b"/bpftime-00000000\0";
    let pid = unsafe { getpid() };
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    unsafe {
        let fd = shm_open(buf.as_ptr(), CREATE, 0o600u32);
        assert!(fd >= 0);
        assert_eq!(shm_unlink(buf.as_ptr()), 0);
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
