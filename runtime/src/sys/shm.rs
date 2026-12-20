// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
use core::ptr;

extern "C" {
    fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "fstat$INODE64"
    )]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    fn close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}

/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
pub unsafe fn map(fd: i32, create: usize, min: usize, prot: i32, len: *mut usize) -> *mut u8 {
    if fd < 0 || len.is_null() {
        if fd >= 0 {
            close(fd);
        }
        return ptr::null_mut();
    }
    // LP64 stat is at most 144 bytes on supported Linux and Darwin ABIs.
    let mut stat = [0i64; 18];
    let size = if cfg!(target_os = "macos") { 12 } else { 6 };
    let sized = create == 0 || (create >= min && ftruncate(fd, create as i64) == 0);
    let valid = sized && fstat(fd, stat.as_mut_ptr()) == 0 && stat[size] > 0;
    let bytes = stat[size] as usize;
    let mut addr = ptr::null_mut();
    // Darwin may round a newly truncated segment up to a full page.
    if valid && bytes >= min && bytes >= create {
        let p = mmap(ptr::null_mut(), bytes, prot, 1, fd, 0); // MAP_SHARED
        if !p.is_null() && p as usize != usize::MAX {
            len.write(bytes);
            addr = p;
        }
    }
    close(fd);
    addr
}

#[test]
fn reject_unsized_shm_before_mapping() {
    extern "C" {
        fn dup(fd: i32) -> i32;
        fn getpid() -> i32;
        fn shm_open(name: *const u8, flags: i32, ...) -> i32;
        fn shm_unlink(name: *const u8) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    let mut buf = *b"/bpftime-00000000\0";
    let pid = unsafe { getpid() };
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    let flags = if cfg!(target_os = "linux") {
        0o2000302
    } else {
        0x01000a02
    };
    let mut len = 0;
    unsafe {
        let fd = shm_open(buf.as_ptr(), flags, 0o600u32);
        assert!(fd >= 0);
        assert_eq!(shm_unlink(buf.as_ptr()), 0);
        assert!(map(dup(fd), 0, 1, 3, &mut len).is_null());
        assert!(map(-1, 0, 1, 3, &mut len).is_null());
        assert!(map(dup(fd), 4096, 1, 3, ptr::null_mut()).is_null());
        let p = map(dup(fd), 4096, 1, 3, &mut len);
        assert!(!p.is_null() && len >= 4096);
        assert!(map(fd, 0, len + 1, 3, &mut len).is_null());
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
        munmap(p, len);
    }
}
