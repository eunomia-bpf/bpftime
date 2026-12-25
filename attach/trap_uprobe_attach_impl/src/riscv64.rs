// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::patch::Instruction;

pub type Regs = [u64; 32];
pub const ALIGN: usize = 2;
pub(crate) const BREAK: u32 = 0x00100073;
pub(crate) const COMPRESSED: u32 = 0x9002;
pub(crate) const PC: usize = 0;
pub(crate) const SP: usize = 2;
pub const RA: usize = 1;
pub const RESULT: usize = 10;
pub(crate) const ARGS: &[usize] = &[10, 11, 12, 13, 14, 15, 16, 17];

pub(crate) fn decode(word: u32) -> Option<(usize, bool)> {
    if word & 3 == 3 {
        let relative = matches!(word & 127, 0x17 | 0x6f | 0x67 | 0x63);
        return (word != BREAK).then_some((4, relative));
    }
    let branch = matches!(word & 0xe003, 0xa001 | 0xc001 | 0xe001);
    let jump = word & 0xe07f == 0x8002 && word & 0xf80 != 0;
    (word & 0xffff != COMPRESSED).then_some((2, branch || jump))
}

pub(crate) fn emulate(r: &mut Regs, insn: Instruction, pc: usize) {
    let w = insn.orig;
    let pc = pc as u64;
    let next = pc + insn.len as u64;
    // Slot zero holds PC in ucontext. Reads of x0 must still return zero.
    r[0] = 0;
    // Immediate bits in descending order, sign extended from the first bit.
    // All branch and jump displacements are multiples of two.
    let relative = |bits: &[u32]| {
        let offset = bits.iter().fold(0, |v, i| (v << 1) | ((w >> i) & 1));
        let shift = 32 - bits.len();
        pc.wrapping_add(((offset << shift) as i32 >> (shift - 1)) as u64)
    };
    let rd = (w as usize >> 7) & 31;
    let a = r[(w as usize >> 15) & 31];
    let b = r[(w as usize >> 20) & 31];
    let (dest, value, target) = match (insn.len, w & 127) {
        // C.J, C.BEQZ / C.BNEZ and C.JR / C.JALR
        (2, _) => match w >> 13 {
            5 => (0, 0, relative(&[12, 8, 10, 9, 6, 7, 2, 11, 5, 4, 3])),
            6 | 7 if (r[8 + (rd & 7)] == 0) == (w >> 13 == 6) => {
                (0, 0, relative(&[12, 6, 5, 2, 11, 10, 4, 3]))
            }
            6 | 7 => (0, 0, next),
            _ => ((w >> 12 & 1) as usize, next, r[rd] & !1),
        },
        (_, 0x17) => (rd, pc.wrapping_add((w & !4095) as i32 as u64), next), // AUIPC
        (_, 0x6f) => {
            // JAL
            let bits = [
                31, 19, 18, 17, 16, 15, 14, 13, 12, 20, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21,
            ];
            (rd, next, relative(&bits))
        }
        (_, 0x67) => (rd, next, a.wrapping_add((w as i32 >> 20) as u64) & !1), // JALR
        _ => {
            // BEQ/BNE, signed BLT/BGE, then unsigned BLTU/BGEU.
            let lt = (a as i64) < (b as i64);
            let conditions = [a == b, a != b, false, false, lt, !lt, a < b, a >= b];
            let take = conditions[(w >> 12 & 7) as usize];
            let bits = [31, 7, 30, 29, 28, 27, 26, 25, 11, 10, 9, 8];
            (0, 0, if take { relative(&bits) } else { next })
        }
    };
    // A write to x0 is discarded by the PC update.
    r[dest] = value;
    r[PC] = target;
}
