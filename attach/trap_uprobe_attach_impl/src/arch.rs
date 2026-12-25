// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod isa;
pub(crate) use isa::*;

// AArch64 and RISC-V already have the register order expected by the callbacks.
// Their naturally aligned full-width patches both use a single word store.
#[cfg(not(target_arch = "x86_64"))]
pub use {
    core::{convert::identity as snapshot, sync::atomic::AtomicU32 as Word},
    isa::{Regs as Gprs, RESULT as RETVAL},
};

pub(crate) fn arg(r: &Regs, n: usize) -> Option<u64> {
    Some(r[*ARGS.get(n)?])
}

pub(crate) fn retval(r: &Regs) -> u64 {
    r[RETVAL]
}
