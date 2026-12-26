// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Linux LP64 interfaces used by the trap backend.
pub use bpftime_attach_common::linux::*;
pub const PROT_READ: i32 = 1;
pub(crate) const PROT_WRITE: i32 = 2;
pub(crate) const PROT_EXEC: i32 = 4;
pub(crate) const SIGTRAP: i32 = 5;
pub(crate) const SA_SIGINFO: i32 = 4;

#[derive(Default)]
#[repr(C)]
pub(crate) struct SigAction {
    pub sa_sigaction: usize,
    _mask: [u64; 16],
    pub sa_flags: i32,
    _restorer: usize,
}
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
