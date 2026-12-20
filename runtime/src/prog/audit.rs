// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[repr(C)]
pub(crate) struct Insn {
    code: u8,
    regs: u8,
    off: i16,
    imm: i32,
}

impl Insn {
    fn src(&self) -> u8 {
        if cfg!(target_endian = "little") {
            self.regs >> 4
        } else {
            self.regs & 15
        }
    }
}

fn calls(insns: impl Iterator<Item = Insn>) -> impl Iterator<Item = (usize, Insn)> {
    let mut words = insns.enumerate();
    core::iter::from_fn(move || {
        while let Some((pc, insn)) = words.next() {
            match insn.code {
                0x18 => {
                    words.next(); // LDDW payload
                }
                0x85 | 0x8d => return Some((pc, insn)),
                _ => {}
            }
        }
        None
    })
}

pub(crate) fn async_bits(insns: impl ExactSizeIterator<Item = Insn>) -> u8 {
    const ELIGIBLE: u8 = 1;
    const TAIL_CALL: u8 = 2;
    const NEEDS_STACK: u8 = 4;
    let mut bits = if insns.len() == 0 { 0 } else { ELIGIBLE };
    for (_, call) in calls(insns) {
        if call.code == 0x8d {
            return 0;
        }
        if call.src() != 0 {
            continue;
        }
        match call.imm {
            12 => bits |= TAIL_CALL | NEEDS_STACK,
            4 | 112..=115 => bits |= NEEDS_STACK,
            // Target mutation, stack walks and unforwarded identity or TLS.
            15 | 27 | 36 | 58 | 67 | 80 | 109 | 117 | 125 | 183 | 184 | 186 | 187 => {
                bits &= !ELIGIBLE
            }
            _ => {}
        }
    }
    bits
}

pub(crate) fn rejected_call(
    insns: impl Iterator<Item = Insn>,
    flags: &[u8],
    signal: bool,
    allow_local: bool,
) -> Option<usize> {
    let required = if signal { 2 } else { 1 }; // HELPER_SIGNAL_SAFE / HELPER_REGISTERED
    for (pc, call) in calls(insns) {
        if call.code == 0x8d {
            // CALLX ends the ordinary audit but cannot enter a signal callback.
            return signal.then_some(pc);
        }
        let allowed = match call.src() {
            0 => flags
                .get(call.imm as usize)
                .is_some_and(|f| f & required != 0),
            1 => !signal || allow_local,
            _ => !signal,
        };
        if !allowed {
            return Some(pc);
        }
    }
    None
}

// uBPF native code has no instruction budget. JA32 uses imm, other jumps use
// off. CALL, CALLX and EXIT do not branch by offset.
pub(crate) fn ubpf_jit_safe(mut insns: impl Iterator<Item = Insn>) -> bool {
    insns.all(|i| {
        if matches!(i.code & 7, 5 | 6) && !matches!(i.code & 0xf0, 0x80 | 0x90) {
            return if i.code == 6 { i.imm >= 0 } else { i.off >= 0 };
        }
        // x86-64 fetch-ALU clobbers the r0 address in RAX during cmpxchg
        // retries. XCHG and CMPXCHG use single instructions.
        !(cfg!(target_arch = "x86_64")
            && matches!(i.code, 0xc3 | 0xdb)
            && i.regs & 15 == 0
            && i.imm & 1 != 0
            && !matches!(i.imm, 0xe1 | 0xf1))
    })
}

#[test]
fn call_admission() {
    let word = |code, imm| Insn {
        code,
        regs: 0,
        off: 0,
        imm,
    };
    let program = || [word(0x18, 0), word(0x8d, 0), word(0x85, 12)].into_iter();
    assert_eq!(async_bits(program()), 7);
    assert_eq!(rejected_call(program(), &[1; 13], false, false), None);
    assert_eq!(rejected_call(program(), &[1; 13], true, false), Some(2));
    let indirect = || [word(0x8d, 0), word(0x85, -1)].into_iter();
    assert_eq!(async_bits(indirect()), 0);
    assert_eq!(rejected_call(indirect(), &[], false, false), None);
    assert_eq!(rejected_call(indirect(), &[], true, true), Some(0));
}

#[test]
#[cfg(target_arch = "x86_64")]
fn fetch_atomic_base() {
    let safe = |regs, imm| {
        ubpf_jit_safe(core::iter::once(Insn {
            code: 0xdb,
            regs,
            off: 0,
            imm,
        }))
    };
    assert!(!safe(0x10, 1));
    assert!(safe(0x11, 1) && safe(0x10, 0xe1) && safe(0x10, 0xf1));
}
