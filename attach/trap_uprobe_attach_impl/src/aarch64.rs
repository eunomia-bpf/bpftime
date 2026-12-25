// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub type Regs = [u64; 34];
pub const ALIGN: usize = 4;
pub(crate) const BREAK: u32 = 0xd4200000;
pub(crate) const PC: usize = 32;
pub(crate) const SP: usize = 31;
pub const RA: usize = 30;
pub const RESULT: usize = 0;
pub(crate) const ARGS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];

pub(crate) fn decode(word: u32) -> Option<(usize, bool)> {
    // Exclude branches, system instructions, ADR/ADRP and literal loads.
    let relative = word & 0x1c000000 == 0x14000000
        || word & 0x1f000000 == 0x10000000
        || word & 0x3b000000 == 0x18000000;
    (!relative).then_some((4, false))
}
