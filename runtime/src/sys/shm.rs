// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
use crate::shm::segment::Root;
use core::{ffi::CStr, ptr, sync::atomic::AtomicUsize};

extern "C" {
    #[cfg(target_os = "macos")]
    fn shm_open(name: *const u8, flags: i32, ...) -> i32;
    #[cfg(target_os = "linux")]
    fn shm_open(name: *const u8, flags: i32, mode: u32) -> i32;
    fn shm_unlink(name: *const u8) -> i32;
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

// A leading slash plus a full NAME_MAX component and NUL.
// flags == -1 requests unlink. Opens use the native O_CLOEXEC flags.
pub fn file(name: &CStr, flags: i32) -> i32 {
    let name = name.to_bytes_with_nul();
    let mut buf = [0; 257];
    let p = match name {
        [b'/', ..] => name.as_ptr(),
        _ if (2..=256).contains(&name.len()) => {
            buf[0] = b'/';
            buf[1..=name.len()].copy_from_slice(name);
            buf.as_ptr()
        }
        _ => return -super::EINVAL as i32,
    };
    unsafe {
        if flags == -1 {
            shm_unlink(p)
        } else {
            shm_open(p, flags, 0o600u32)
        }
    }
}

#[test]
fn reject_unsized_shm_before_mapping() {
    extern "C" {
        fn dup(fd: i32) -> i32;
        fn getpid() -> i32;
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
        let fd = file(CStr::from_ptr(buf.as_ptr().add(1).cast()), flags);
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

// Layout 1 ends with 16 roots following the platform mutex.
pub struct Segment {
    base: *mut u8,
    len: usize,
    first: usize,
}
pub unsafe fn view(base: *mut u8, len: usize, first: usize) -> Option<Segment> {
    let addr = base as usize;
    (addr != 0
        && (addr | first) % 8 == 0
        && (24 + size_of::<[Root; 16]>()..=len).contains(&first)
        && len <= isize::MAX as usize)
        .then_some(Segment { base, len, first })
}
impl Segment {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn first(&self) -> usize {
        self.first
    }
    pub fn addr(&self) -> usize {
        self.base as usize
    }
    pub fn word(&self, i: usize) -> Option<&AtomicUsize> {
        (i % 8 == 0 && i < (self.len & !7)).then(|| unsafe { &*self.base.add(i).cast() })
    }
    pub fn roots(&self) -> &[Root; 16] {
        unsafe { &*self.base.add(self.first).cast::<[Root; 16]>().sub(1) }
    }
}
