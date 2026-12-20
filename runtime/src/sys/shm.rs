// SPDX-License-Identifier: MIT
//! Open existing POSIX objects at setup only. The owner must never truncate
//! live mappings. A creator can publish the name before it sizes the object.
use core::{
    ffi::{c_char, CStr},
    ptr,
};

// LP64 struct stat is 128 or 144 bytes on the supported Linux ABIs,
// 144 on Darwin (INODE64). Only st_size at offset 48 / 96 is read.
#[cfg(target_os = "linux")]
const O_CLOEXEC: i32 = 0o2000000;
#[cfg(target_os = "macos")]
const O_CLOEXEC: i32 = 0x01000000;
extern "C" {
    #[cfg(target_os = "linux")]
    fn shm_open(name: *const c_char, flags: i32, mode: u32) -> i32;
    #[cfg(target_os = "macos")]
    fn shm_open(name: *const c_char, flags: i32, ...) -> i32;
    fn shm_unlink(name: *const c_char) -> i32;
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "fstat$INODE64"
    )]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    fn close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

pub struct Mapping(*mut u8, usize);
impl Mapping {
    pub fn open(name: &CStr, len: usize) -> Option<Self> {
        if len == 0 || len > isize::MAX as usize {
            return None;
        }
        let mut stat = [0i64; 18];
        let size = if cfg!(target_os = "macos") { 12 } else { 6 };
        unsafe {
            let fd = shm_open(name.as_ptr(), 2 | O_CLOEXEC, 0u32); // O_RDWR
            if fd < 0 {
                return None;
            }
            // mmap itself can succeed on a zero-byte object and SIGBUS on access.
            let valid = fstat(fd, stat.as_mut_ptr()) == 0 && stat[size] >= len as i64;
            // PROT_READ | PROT_WRITE, MAP_SHARED. Close even on a failed size check.
            let addr = valid.then(|| mmap(ptr::null_mut(), len, 3, 1, fd, 0));
            close(fd);
            addr.filter(|&p| p as usize != usize::MAX)
                .map(|p| Self(p, len))
                .filter(|m| !m.0.is_null())
        }
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.0, self.1);
        }
    }
}
pub fn unlink(name: &CStr) -> bool {
    unsafe { shm_unlink(name.as_ptr()) == 0 }
}

#[test]
fn reject_unsized_shm_before_mapping() {
    extern "C" {
        fn getpid() -> i32;
        fn ftruncate(fd: i32, len: i64) -> i32;
    }
    let mut buf = *b"/bpftime-00000000\0";
    let pid = unsafe { getpid() };
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    let Ok(name) = CStr::from_bytes_with_nul(&buf) else {
        unreachable!()
    };
    let create_excl = if cfg!(target_os = "linux") {
        0o300
    } else {
        0xa00
    };
    unsafe {
        let fd = shm_open(name.as_ptr(), 2 | O_CLOEXEC | create_excl, 0o600u32);
        assert!(fd >= 0);
        let empty = Mapping::open(name, 1);
        let rc = ftruncate(fd, 4096);
        close(fd);
        let short = Mapping::open(name, 4097);
        let full = Mapping::open(name, 4096);
        assert!(unlink(name));
        assert!(empty.is_none() && short.is_none() && rc == 0);
        let Some(mapping) = full else {
            panic!("sized SHM rejected")
        };
        mapping.as_ptr().add(4095).write_volatile(1);
        assert_eq!(mapping.as_ptr().add(4095).read_volatile(), 1);
    }
}
