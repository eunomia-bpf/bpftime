// SPDX-License-Identifier: MIT
use super::*;

pub type Regs = [u64; 32];
pub const BREAK: u32 = 0x00100073;
const COMPRESSED: u32 = 0x9002;

pub fn regs(uc: &mut libc::ucontext_t) -> &mut Regs {
    &mut uc.uc_mcontext.__gregs
}
pub fn pc(r: &Regs) -> usize {
    r[0] as usize
}
pub fn sp(r: &Regs) -> u64 {
    r[2]
}
pub fn ra(r: &mut Regs) -> &mut u64 {
    &mut r[1]
}
pub fn set_pc(r: &mut Regs, addr: usize) {
    r[0] = addr as u64
}
pub fn snapshot(r: &Regs, ip: usize) -> Regs {
    let mut copy = *r;
    set_pc(&mut copy, ip);
    copy
}
pub fn arg(r: &Regs, n: usize) -> Option<u64> {
    r[10..18].get(n).copied()
}
pub fn retval(r: &Regs) -> u64 {
    r[10]
}
pub fn finish(r: &mut Regs, value: u64) {
    r[10] = value;
    r[0] = r[1];
}

pub unsafe fn decode(addr: usize) -> Option<Instruction> {
    if addr & 1 != 0 {
        return None;
    }
    let half = (addr as *const u16).read() as u32;
    if half & 3 != 3 {
        let branch = matches!(half & 0xe003, 0xa001 | 0xc001 | 0xe001);
        let jump = half & 0xe07f == 0x8002 && half & 0xf80 != 0;
        return (half != COMPRESSED).then_some(Instruction {
            orig: half,
            len: 2,
            trap: COMPRESSED,
            emulate: branch || jump,
        });
    }
    let orig = (addr as *const u32).read_unaligned();
    (orig != BREAK).then_some(Instruction {
        orig,
        len: 4,
        trap: BREAK,
        emulate: matches!(orig & 127, 0x17 | 0x6f | 0x67 | 0x63),
    })
}

pub unsafe fn flush(addr: usize, len: usize) {
    extern "C" {
        fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    }
    __riscv_flush_icache(addr, addr + len, 0);
}

pub unsafe fn patch(addr: usize, data: u32, len: usize) {
    let half = |p, v| {
        AtomicU16::from_ptr(p as *mut u16).store(v, Release);
        flush(addr, len);
    };
    if len == 2 {
        half(addr, data as u16);
    } else if addr & 3 == 0 {
        AtomicU32::from_ptr(addr as *mut u32).store(data, SeqCst);
        flush(addr, len);
    } else {
        // Every intermediate fetch must see a complete compressed trap.
        SPLITS.fetch_add(1, Relaxed);
        half(addr, COMPRESSED as u16);
        half(addr + 2, (data >> 16) as u16);
        half(addr, data as u16);
    }
}

fn signed(v: u32, bits: u32) -> u64 {
    ((v << (32 - bits)) as i32 >> (32 - bits)) as u64
}

pub fn emulate(r: &mut Regs, i: Instruction, pc: usize) {
    let w = i.orig;
    let pc = pc as u64;
    let next = pc + i.len as u64;
    // Slot zero holds PC in ucontext. Reads of x0 must still return zero.
    let read = |reg: u32| if reg == 0 { 0 } else { r[(reg & 31) as usize] };
    let field = |from: u32, mask: u32, to: u32| ((w >> from) & mask) << to;
    let mut rd = (w as usize >> 7) & 31;
    let mut link = next;
    let target = if i.len == 2 {
        rd = 0;
        match w >> 13 {
            5 => {
                // C.J
                let imm = field(12, 1, 11)
                    | field(11, 1, 4)
                    | field(9, 3, 8)
                    | field(8, 1, 10)
                    | field(7, 1, 6)
                    | field(6, 1, 7)
                    | field(3, 7, 1)
                    | field(2, 1, 5);
                pc.wrapping_add(signed(imm, 12))
            }
            6 | 7 => {
                // C.BEQZ / C.BNEZ
                let imm = field(12, 1, 8)
                    | field(10, 3, 3)
                    | field(5, 3, 6)
                    | field(3, 3, 1)
                    | field(2, 1, 5);
                if (read(8 + ((w >> 7) & 7)) == 0) == (w >> 13 == 6) {
                    pc.wrapping_add(signed(imm, 9))
                } else {
                    next
                }
            }
            _ => {
                // C.JR / C.JALR
                rd = ((w >> 12) & 1) as usize;
                read((w >> 7) & 31) & !1
            }
        }
    } else {
        let a = read((w >> 15) & 31);
        match w & 127 {
            0x17 => {
                // AUIPC
                link = pc.wrapping_add((w & !4095) as i32 as u64);
                next
            }
            0x6f => {
                // JAL
                let imm =
                    field(31, 1, 20) | field(12, 255, 12) | field(20, 1, 11) | field(21, 1023, 1);
                pc.wrapping_add(signed(imm, 21))
            }
            0x67 => a.wrapping_add((w as i32 >> 20) as u64) & !1, // JALR
            _ => {
                rd = 0;
                let b = read((w >> 20) & 31);
                let take = match (w >> 12) & 7 {
                    0 => a == b,
                    1 => a != b,
                    4 => (a as i64) < (b as i64),
                    5 => (a as i64) >= (b as i64),
                    6 => a < b,
                    7 => a >= b,
                    _ => false,
                };
                let imm = field(31, 1, 12) | field(7, 1, 11) | field(25, 63, 5) | field(8, 15, 1);
                if take {
                    pc.wrapping_add(signed(imm, 13))
                } else {
                    next
                }
            }
        }
    };
    if rd != 0 {
        r[rd] = link;
    }
    r[0] = target;
}
