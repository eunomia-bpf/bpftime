// SPDX-License-Identifier: MIT
//! Linux LP64 interfaces used by the trap backend.
use super::{null_mut, Ptr};
use core::ffi::c_char;

pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const ENOMEM: i32 = 12;
pub const EBUSY: i32 = 16;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const EOPNOTSUPP: i32 = 95;
pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const PROT_EXEC: i32 = 4;
pub const MAP_PRIVATE: i32 = 2;
pub const MAP_ANONYMOUS: i32 = 0x20;
pub const MAP_FAILED: Ptr = usize::MAX as _;
pub const SIGTRAP: i32 = 5;
pub const SIG_DFL: usize = 0;
pub const SIG_IGN: usize = 1;
pub const SA_SIGINFO: i32 = 4;
pub const SA_RESTART: i32 = 0x10000000;
pub const SA_NODEFER: i32 = 0x40000000;

#[derive(Default)]
#[repr(C)]
pub struct SigAction {
    pub sa_sigaction: usize,
    mask: [u64; 16],
    pub sa_flags: i32,
    restorer: usize,
}

// Only the prefixes through si_code and the general registers are accessed.
// x86 stores the signal mask after mcontext. On arm64 and riscv64 the mask
// precedes mcontext, which is aligned to 16 bytes for the vector registers.
#[repr(C)]
pub struct SigInfo {
    signo: i32,
    errno: i32,
    pub si_code: i32,
}

#[repr(C)]
pub struct UContext {
    flags: usize,
    link: Ptr,
    stack: [usize; 3],
    #[cfg(not(target_arch = "x86_64"))]
    mask_and_padding: [u64; 17],
    pub regs: super::arch::Gprs,
}

pub fn map(len: usize, prot: i32) -> Ptr {
    let flags = MAP_PRIVATE | MAP_ANONYMOUS;
    unsafe { mmap(null_mut(), len, prot, flags, -1, 0) }
}

pub fn writable(size: usize) -> Result<Ptr, i32> {
    let p = map(size, PROT_READ | PROT_WRITE);
    (p != MAP_FAILED && !p.is_null())
        .then_some(p)
        .ok_or(-ENOMEM)
}

pub fn yield_now() {
    unsafe {
        sched_yield();
    }
}

extern "C" {
    fn sched_yield() -> i32;
    pub fn sigaction(sig: i32, action: *const SigAction, old: *mut SigAction) -> i32;
    pub fn raise(sig: i32) -> i32;
    pub fn getpagesize() -> i32;
    pub fn mmap(addr: Ptr, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> Ptr;
    pub fn munmap(addr: Ptr, len: usize) -> i32;
    pub fn mprotect(addr: Ptr, len: usize, prot: i32) -> i32;
    pub fn fopen(path: *const c_char, mode: *const c_char) -> Ptr;
    pub fn fgets(buf: *mut c_char, n: i32, stream: Ptr) -> *mut c_char;
    pub fn fclose(stream: Ptr) -> i32;
    pub fn sscanf(buf: *const c_char, format: *const c_char, ...) -> i32;
}
