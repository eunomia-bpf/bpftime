// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux LP64 interfaces used by the trap backend.
use super::Ptr;
pub use bpftime_attach_common::linux::{EEXIST, EINVAL, EIO, ENOENT, EOPNOTSUPP};
pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const PROT_EXEC: i32 = 4;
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
    #[cfg(target_arch = "aarch64")]
    fault_address: u64,
    pub regs: super::arch::Gprs,
}

unsafe extern "C" {
    pub fn sigaction(sig: i32, action: *const SigAction, old: *mut SigAction) -> i32;
    pub fn raise(sig: i32) -> i32;
    pub safe fn getpagesize() -> i32;
    #[cfg(target_arch = "riscv64")]
    pub fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    #[cfg(target_arch = "aarch64")]
    pub fn __clear_cache(begin: usize, end: usize);
    pub fn mprotect(addr: Ptr, len: usize, prot: i32) -> i32;
}

#[cfg(test)]
pub use bpftime_attach_common::linux::EBUSY;
