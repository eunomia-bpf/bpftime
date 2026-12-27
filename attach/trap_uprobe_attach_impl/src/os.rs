// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Linux LP64 interfaces used by the trap backend.
use super::Ptr;
pub use bpftime_runtime::linux::{
    flush_icache, getpagesize, mprotect, raise, sigaction, EEXIST, EINVAL, EIO, ENOENT, EOPNOTSUPP,
};
pub use bpftime_runtime::sys::abi::{PROT_EXEC, PROT_READ, PROT_WRITE};
pub(crate) const SIGTRAP: i32 = 5;
pub(crate) const SIG_DFL: usize = 0;
pub(crate) const SIG_IGN: usize = 1;
pub(crate) const SA_SIGINFO: i32 = 4;
pub(crate) const SA_RESTART: i32 = 0x10000000;
pub(crate) const SA_NODEFER: i32 = 0x40000000;

#[derive(Default)]
#[repr(C)]
pub(crate) struct SigAction {
    pub sa_sigaction: usize,
    mask: [u64; 16],
    pub sa_flags: i32,
    restorer: usize,
}

// Only the prefixes through si_code and the general registers are accessed.
// x86 stores the signal mask after mcontext. On arm64 and riscv64 the mask
// precedes mcontext, which is aligned to 16 bytes for the vector registers.
#[repr(C)]
pub(crate) struct SigInfo {
    signo: i32,
    errno: i32,
    pub si_code: i32,
}

#[repr(C)]
pub(crate) struct UContext {
    flags: usize,
    link: Ptr,
    stack: [usize; 3],
    #[cfg(not(target_arch = "x86_64"))]
    mask_and_padding: [u64; 17],
    #[cfg(target_arch = "aarch64")]
    fault_address: u64,
    pub regs: super::arch::Gprs,
}

#[cfg(test)]
pub(crate) use bpftime_runtime::linux::EBUSY;
