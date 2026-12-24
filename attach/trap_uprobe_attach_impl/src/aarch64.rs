// SPDX-License-Identifier: MIT
pub type Regs = [u64; 34];
pub type Word = core::sync::atomic::AtomicU32;
pub const ALIGN: usize = 4;
pub const BREAK: u32 = 0xd4200000;
pub const PC: usize = 32;
pub const SP: usize = 31;
pub const RA: usize = 30;
pub use RESULT as RETVAL;
pub const RESULT: usize = 0;
pub const ARGS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];

pub fn decode(word: u32) -> Option<(usize, bool)> {
    // Exclude branches, system instructions, ADR/ADRP and literal loads.
    let relative = word & 0x1c000000 == 0x14000000
        || word & 0x1f000000 == 0x10000000
        || word & 0x3b000000 == 0x18000000;
    (!relative).then_some((4, false))
}
