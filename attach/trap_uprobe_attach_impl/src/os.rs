// SPDX-License-Identifier: MIT
//! Linux LP64 interfaces used by the trap backend.
use core::ffi::{c_char, c_void};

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
pub const MAP_FAILED: *mut c_void = usize::MAX as _;
pub const SIGTRAP: i32 = 5;
pub const SIG_DFL: usize = 0;
pub const SIG_IGN: usize = 1;
pub const SA_SIGINFO: i32 = 4;
pub const SA_RESTART: i32 = 0x10000000;
pub const SA_NODEFER: i32 = 0x40000000;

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
    link: *mut c_void,
    stack: [usize; 3],
    #[cfg(not(target_arch = "x86_64"))]
    mask_and_padding: [u64; 17],
    pub regs: super::arch::Gprs,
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
    pub fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    pub fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    pub fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    pub fn fgets(buf: *mut c_char, n: i32, stream: *mut c_void) -> *mut c_char;
    pub fn fclose(stream: *mut c_void) -> i32;
    pub fn sscanf(buf: *const c_char, format: *const c_char, ...) -> i32;
}
