// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::Instruction;
pub type Regs = [u64; 34];
#[repr(C)]
pub struct Gprs {
    fault_address: u64,
    regs: [u64; 31],
    sp: u64,
    pc: u64,
    pstate: u64,
}
pub const BREAK: u32 = 0xd4200000;

pub fn pc(r: &Gprs) -> usize {
    r.pc as usize
}
pub fn set_pc(r: &mut Gprs, ip: usize) {
    r.pc = ip as u64
}
pub fn sp(r: &Gprs) -> u64 {
    r.sp
}
pub fn ra(r: &mut Gprs) -> *mut u64 {
    &mut r.regs[30]
}
pub fn snapshot(r: &Gprs, ip: usize) -> Regs {
    let mut out = [0; 34];
    out[..31].copy_from_slice(&r.regs);
    out[31] = r.sp;
    out[32] = ip as u64;
    out[33] = r.pstate;
    out
}
pub fn arg(r: &Regs, n: usize) -> Option<u64> {
    r[..8].get(n).copied()
}
pub fn retval(r: &Regs) -> u64 {
    r[0]
}
pub fn finish(r: &mut Gprs, value: u64, ret: u64) {
    r.regs[0] = value;
    r.pc = ret;
}
pub fn decode(orig: u32) -> Option<Instruction> {
    // Exclude branches, system instructions, ADR/ADRP and literal loads.
    if orig & 0x1c000000 == 0x14000000
        || orig & 0x1f000000 == 0x10000000
        || orig & 0x3b000000 == 0x18000000
    {
        return None;
    }
    Some(Instruction {
        orig,
        len: 4,
        trap: BREAK,
        emulate: false,
    })
}
