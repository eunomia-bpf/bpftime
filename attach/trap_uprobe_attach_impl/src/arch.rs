// SPDX-License-Identifier: MIT
#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod isa;
pub use isa::*;

#[cfg(not(target_arch = "x86_64"))]
pub type Gprs = Regs;
#[cfg(not(target_arch = "x86_64"))]
pub use core::convert::identity as snapshot;

pub fn arg(r: &Regs, n: usize) -> Option<u64> {
    Some(r[*ARGS.get(n)?])
}

pub fn retval(r: &Regs) -> u64 {
    r[RETVAL]
}
