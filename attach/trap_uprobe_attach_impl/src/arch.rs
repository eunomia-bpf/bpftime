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

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Instruction {
    pub orig: u32,
    pub len: usize,
    pub emulate: bool,
}

pub(crate) fn instruction(limit: usize, byte: impl Fn(usize) -> u8) -> Option<Instruction> {
    let mut word = core::array::from_fn(|i| if i < limit { byte(i) } else { 0 });
    let (len, emulate) = decode(u32::from_ne_bytes(word))?;
    // The relocation slot stores one word. Never copy a partial instruction.
    word.get_mut(len..)?.fill(0);
    let orig = u32::from_ne_bytes(word);
    (len <= limit).then_some(Instruction { orig, len, emulate })
}

pub(crate) fn arg(r: &Regs, n: usize) -> Option<u64> {
    Some(r[*ARGS.get(n)?])
}

pub(crate) fn retval(r: &Regs) -> u64 {
    r[RETVAL]
}
