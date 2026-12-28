// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Linux LP64 interfaces used by the trap backend.
pub use bpftime_runtime::linux::*;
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
    _mask: [u64; 16],
    pub sa_flags: i32,
    _restorer: usize,
}

// Only the prefixes through si_code and the general registers are accessed.
// x86 stores the signal mask after mcontext. On arm64 and riscv64 the mask
// precedes mcontext, which is aligned to 16 bytes for the vector registers.
#[repr(C)]
pub(crate) struct SigInfo {
    _head: [i32; 2],
    pub si_code: i32,
}

#[repr(C)]
pub(crate) struct UContext {
    _head: [usize; 5],
    #[cfg(not(target_arch = "x86_64"))]
    _mask: [u64; 17],
    #[cfg(target_arch = "aarch64")]
    _fault: u64,
    pub regs: super::arch::Gprs,
}
