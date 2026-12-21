// SPDX-License-Identifier: MIT
use super::*;
pub type Regs = [u64; 34];
use libc::mcontext_t as Gprs;
pub const BREAK: u32 = 0xd4200000;

pub fn regs(uc: &mut libc::ucontext_t) -> &mut Gprs {
    &mut uc.uc_mcontext
}
pub fn pc(r: &Gprs) -> usize {
    r.pc as usize
}
pub fn set_pc(r: &mut Gprs, ip: usize) {
    r.pc = ip as u64
}
pub fn sp(r: &Gprs) -> u64 {
    r.sp
}
pub fn ra(r: &mut Gprs) -> &mut u64 {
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
pub fn finish(r: &mut Gprs, value: u64) {
    r.regs[0] = value;
    r.pc = r.regs[30];
}
pub unsafe fn decode(addr: usize) -> Option<Instruction> {
    if addr & 3 != 0 {
        return None;
    }
    let orig = (addr as *const u32).read();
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
pub unsafe fn flush(addr: usize, len: usize) {
    extern "C" {
        fn __clear_cache(begin: usize, end: usize);
    }
    __clear_cache(addr, addr + len);
}
pub unsafe fn patch(addr: usize, data: u32, len: usize) {
    AtomicU32::from_ptr(addr as *mut u32).store(data, SeqCst);
    flush(addr, len);
}
