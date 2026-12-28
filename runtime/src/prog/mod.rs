// SPDX-License-Identifier: MIT
pub(crate) mod aot;
pub(crate) mod audit;
pub(crate) mod tail;
pub(crate) mod vm;

/// Bound the byte span before copying or walking caller-supplied instructions.
pub(crate) fn instruction_bytes(addr: usize, count: usize) -> Option<usize> {
    let bytes = count.checked_mul(size_of::<audit::Insn>())?;
    addr.checked_add(bytes)?;
    (addr != 0 && bytes <= isize::MAX as usize).then_some(bytes)
}
