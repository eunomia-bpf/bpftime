/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Instruction-stream admission for loading and trap execution.

const LDDW: u8 = 0x18;
const CALL: u8 = 0x85;
const CALLX: u8 = 0x8d;

#[rustfmt::skip]
#[repr(C)]
struct Insn { code: u8, regs: u8, off: i16, imm: i32 }

#[inline]
unsafe fn insn_at(p: *const u8, i: usize) -> Insn {
    p.add(i * 8).cast::<Insn>().read_unaligned()
}

#[rustfmt::skip]
#[no_mangle]
pub extern "C" fn bpftime_rs_audit_async_insns(insns: *const u8, n: usize) -> u8 {
    if insns.is_null() || n == 0 { return 0; }
    let mut bits = 1;
    let mut i = 0;
    while i < n {
        let inb = unsafe { insn_at(insns, i) };
        if inb.code == LDDW { i += 2; continue; } // Second word is data.
        if inb.code == CALLX { return 0; }
        if inb.code == CALL && inb.regs >> 4 == 0 {
            match inb.imm {
                12 => bits |= 2 | 4,
                4 | 112 | 113 | 114 | 115 => bits |= 4,
                15 | 27 | 36 | 58 | 67 | 80 | 109 | 117 | 125 | 183 | 184 | 186 | 187 => bits &= !1,
                _ => {}
            }
        }
        i += 1;
    }
    bits
}

#[rustfmt::skip]
#[no_mangle]
pub extern "C" fn bpftime_rs_audit_prog_helpers(insns: *const u8, n: usize, flags: *const u8, flags_len: usize, mode: u32, bad_out: *mut i32) -> i32 {
    let signal = mode & 1 != 0;
    let allow_local = mode & 2 != 0;
    let mut i = 0;
    while i < n {
        let inb = unsafe { insn_at(insns, i) };
        if inb.code == LDDW { i += 2; continue; }
        if inb.code == CALLX { return if signal { -1 } else { 0 }; } // No static target.
        if inb.code == CALL {
            let src = inb.regs >> 4;
            if !signal && src != 0 { i += 1; continue; }
            if signal && src == 1 {
                // Only LLVM resolves local calls itself at load time.
                if !allow_local { return -1; }
            } else {
                let id = inb.imm as u32 as usize;
                let required = if signal { 2 } else { 1 };
                if src != 0 || flags.is_null() || id >= flags_len || (unsafe { *flags.add(id) } & required) == 0 {
                    if !bad_out.is_null() { unsafe { bad_out.write(inb.imm) }; }
                    return if signal { -3 } else { -2 };
                }
            }
        }
        i += 1;
    }
    0
}

#[rustfmt::skip]
#[no_mangle]
pub extern "C" fn bpftime_rs_ubpf_jit_reject_reason(insns: *const u8, n: usize, check_x86_r0_fetch: u8) -> u32 {
    let mut unsafe_fetch = false;
    for i in 0..n {
        let inb = unsafe { insn_at(insns, i) };
        let cls = inb.code & 7;
        if (cls == 5 || cls == 6) && inb.code & 0xf0 != 0x80 && inb.code & 0xf0 != 0x90 {
            let backward = if inb.code == 6 { inb.imm < 0 } else { inb.off < 0 };
            if backward { return 1; } // uBPF's JIT has no jump instruction limit.
        }
        if check_x86_r0_fetch != 0 && (inb.code == 0xc3 || inb.code == 0xdb)
            && inb.regs & 15 == 0 && inb.imm & 1 != 0 && inb.imm != 0xe1 && inb.imm != 0xf1
        {
            // cmpxchg retry reuses r0/RAX as its address after the fetch loads the old value there.
            unsafe_fetch = true;
        }
    }
    // These historical scans inspect every word, including LDDW data.
    if unsafe_fetch { 2 } else { 0 }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests {
    use super::*;
    macro_rules! i { ($c:expr, $r:expr, $o:expr, $m:expr) => { Insn { code: $c, regs: $r, off: $o, imm: $m } }; }
    macro_rules! c { ($id:expr) => { i!(CALL, 0, 0, $id) }; }
    fn p(w: &[Insn]) -> (*const u8, usize) { (w.as_ptr().cast(), w.len()) }
    fn ah(w: &[Insn]) -> u8 { let (p, n) = p(w); bpftime_rs_audit_async_insns(p, n) }
    fn ha(w: &[Insn], f: &[u8], mode: u32) -> i32 {
        let (p, n) = p(w);
        bpftime_rs_audit_prog_helpers(p, n, f.as_ptr(), f.len(), mode, core::ptr::null_mut())
    }
    fn jr(w: &[Insn], x86: u8) -> u32 { let (p, n) = p(w); bpftime_rs_ubpf_jit_reject_reason(p, n, x86) }

    #[test]
    fn async_paths() {
        assert_eq!(bpftime_rs_audit_async_insns(core::ptr::null(), 1), 0); assert_eq!(bpftime_rs_audit_async_insns(1usize as *const u8, 0), 0);
        assert_eq!(ah(&[i!(0xb7, 0, 0, 0)]), 1); assert_eq!(ah(&[c!(12)]), 7);
        for id in [4, 112, 113, 114, 115] { assert_eq!(ah(&[c!(id)]), 5); }
        for id in [15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187] { assert_eq!(ah(&[c!(id)]), 0); }
        assert_eq!(ah(&[c!(12), c!(109)]), 6); assert_eq!(ah(&[i!(CALLX, 0, 0, 0)]), 0);
        assert_eq!(ah(&[i!(LDDW, 0, 0, 0), i!(CALLX, 0, 0, 0)]), 1);
    }
    #[test]
    fn helper_paths() {
        let f = [1u8, 2, 3];
        assert_eq!(ha(&[c!(0)], &f, 0), 0); assert_eq!(ha(&[c!(1)], &f, 0), -2);
        assert_eq!(ha(&[c!(9)], &f, 0), -2); assert_eq!(ha(&[c!(9)], &[], 0), -2);
        assert_eq!(ha(&[c!(0)], &f, 1), -3); assert_eq!(ha(&[c!(2)], &f, 1), 0);
        assert_eq!(ha(&[c!(9)], &f, 1), -3); assert_eq!(ha(&[i!(CALL, 0x20, 0, 2)], &f, 1), -3);
        let w = [c!(9)]; let (p, n) = p(&w); let mut bad = 0;
        assert_eq!(bpftime_rs_audit_prog_helpers(p, n, core::ptr::null(), 0, 0, &mut bad), -2); assert_eq!(bad, 9);
        assert_eq!(ha(&[i!(CALLX, 0, 0, 0), c!(9)], &f, 0), 0); assert_eq!(ha(&[i!(CALLX, 0, 0, 0)], &f, 1), -1);
        assert_eq!(ha(&[i!(LDDW, 0, 0, 0), c!(9)], &f, 0), 0); assert_eq!(ha(&[i!(LDDW, 0, 0, 0), c!(9)], &f, 1), 0);
        assert_eq!(ha(&[i!(CALL, 0x10, 0, 9)], &f, 0), 0); assert_eq!(ha(&[i!(CALL, 0x10, 0, 9)], &f, 1), -1);
        assert_eq!(ha(&[i!(CALL, 0x10, 0, 9)], &f, 3), 0);
    }
    #[test]
    fn jit_paths() {
        assert_eq!(jr(&[i!(0x95, 0, -1, 0), i!(0x85, 0, -1, 0)], 1), 0);
        assert_eq!(jr(&[i!(5, 0, -1, 0)], 0), 1); assert_eq!(jr(&[i!(5, 0, 1, 0)], 0), 0);
        assert_eq!(jr(&[i!(6, 0, 0, -1)], 0), 1); assert_eq!(jr(&[i!(6, 0, -1, 1)], 0), 0);
        assert_eq!(jr(&[i!(6, 0, 0, 1)], 0), 0);
        assert_eq!(jr(&[i!(0xdb, 0, 0, 1), i!(5, 0, -1, 0)], 1), 1);
        assert_eq!(jr(&[i!(5, 0, 1, 0), i!(0xdb, 0, 0, 1)], 1), 2);
        assert_eq!(jr(&[i!(0xc3, 0, 0, 1)], 1), 2); assert_eq!(jr(&[i!(0xdb, 0, 0, 1)], 1), 2);
        assert_eq!(jr(&[i!(0xdb, 1, 0, 1)], 1), 0); assert_eq!(jr(&[i!(0xdb, 0, 0, 0)], 1), 0);
        assert_eq!(jr(&[i!(0xdb, 0, 0, 0xe1)], 1), 0); assert_eq!(jr(&[i!(0xdb, 0, 0, 0xf1)], 1), 0);
        assert_eq!(jr(&[i!(0xdb, 0, 0, 1)], 0), 0); assert_eq!(jr(&[i!(LDDW, 0, 0, 0), i!(5, 0, -1, 0)], 0), 1);
    }
}
