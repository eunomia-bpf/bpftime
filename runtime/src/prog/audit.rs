// SPDX-License-Identifier: MIT
pub(crate) use bpftime_vm::Insn;
use core::borrow::Borrow;

// The second LDDW word is payload even when it resembles an instruction.
// Enumerate before skipping it so rejections retain their original PC.
fn opcodes<T: Borrow<Insn>>(
    words: impl Iterator<Item = T>,
    select: impl Fn(u8) -> bool,
) -> impl Iterator<Item = (usize, T)> {
    let mut words = words.enumerate();
    core::iter::from_fn(move || loop {
        let (pc, insn) = words.next()?;
        let code = insn.borrow().code;
        if code == 0x18 {
            words.next();
        }
        return_if!(select(code), Some((pc, insn)));
    })
}

// LDDW pseudo map fd (1) and map value (2) both retain the map.
pub fn map_fds(words: impl Iterator<Item = Insn>, values: bool) -> impl Iterator<Item = i32> {
    opcodes(words, |code| code == 0x18)
        .filter_map(move |(_, i)| (i.src() == 1 || values && i.src() == 2).then_some(i.imm))
}

// Only the program's private instruction copy is rewritten, before any audit.
pub fn neutralize(code: &mut [Insn]) {
    for (_, i) in opcodes(code.iter_mut(), |code| code == 0x85) {
        if (i.src(), i.imm) == (0, 0xbad2310) {
            *i = bpftime_vm::insn(0x95, 0, 0, 0);
        }
    }
}
const REGISTERED: u8 = 1;
const SIGNAL_SAFE: u8 = 2;
pub(crate) fn registered(safe: bool) -> u8 {
    REGISTERED | (u8::from(safe) * SIGNAL_SAFE)
}

// Return the first rejected PC (or the instruction count) and async eligibility.
pub(crate) fn inspect(
    insns: impl ExactSizeIterator<Item = Insn>,
    flags: &[u8],
    signal: bool,
) -> (usize, u8) {
    const ELIGIBLE: u8 = 1;
    const TAIL_CALL: u8 = 2;
    const NEEDS_STACK: u8 = 4;
    let required = if signal { SIGNAL_SAFE } else { REGISTERED };
    let mut rejected = insns.len();
    let mut bits = if rejected == 0 { 0 } else { ELIGIBLE };
    for (pc, call) in opcodes(insns, |code| matches!(code, 0x85 | 0x8d)) {
        // CALLX ends the ordinary audit but cannot enter a signal callback.
        if call.code == 0x8d {
            return (if signal { rejected.min(pc) } else { rejected }, 0);
        }
        if call.src() != 0 {
            if signal {
                rejected = rejected.min(pc);
            }
            continue;
        }
        if flags.get(call.imm as usize).copied().unwrap_or(0) & required == 0 {
            rejected = rejected.min(pc);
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
    (rejected, bits)
}

// uBPF native code has no instruction budget. JA32 uses imm, other jumps use
// off. CALL, CALLX and EXIT do not branch by offset.
pub(crate) fn ubpf_jit_safe(mut insns: impl Iterator<Item = Insn>) -> bool {
    insns.all(|i| match i.code {
        6 => i.imm >= 0,
        op if matches!(op & 7, 5 | 6) && !matches!(op & 0xf0, 0x80 | 0x90) => i.off >= 0,
        // x86-64 fetch-ALU clobbers the r0 address in RAX during cmpxchg
        // retries. XCHG and CMPXCHG use single instructions.
        #[cfg(target_arch = "x86_64")]
        0xc3 | 0xdb if i.regs & 15 == 0 => i.imm & 1 == 0 || matches!(i.imm, 0xe1 | 0xf1),
        _ => true,
    })
}

#[cfg(test)]
fn word(code: u8, imm: i32) -> Insn {
    Insn {
        code,
        imm,
        ..Insn::default()
    }
}

#[test]
fn call_admission() {
    let mut flags = [0; 110];
    flags[7] = registered(false);
    for (id, pc) in [(109, 1), (7, 3)] {
        let code = [word(0xb7, 0), word(0x85, id), word(0x95, 0)];
        assert_eq!(inspect(code.into_iter(), &flags, false).0, pc);
    }
    let program = || [word(0x18, 0), word(0x8d, 0), word(0x85, 12)].into_iter();
    assert_eq!(inspect(program(), &[1; 13], false), (3, 7));
    assert_eq!(inspect(program(), &[1; 13], true), (2, 7));
    let indirect = || [word(0x8d, 0), word(0x85, -1)].into_iter();
    assert_eq!(inspect(indirect(), &[], false), (2, 0));
    assert_eq!(inspect(indirect(), &[], true), (0, 0));

    let audit = |op| inspect([op, word(0x95, 0)].into_iter(), &[], false).1;
    assert_eq!(audit(word(0x85, 12)) & 7, 7);
    assert_eq!(audit(word(0xb7, 42)), 1);
    assert_eq!(audit(word(0x8d, 0)), 0);
    for id in [15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187] {
        assert_eq!(audit(word(0x85, id)) & 1, 0);
    }
}
#[test]
#[cfg(target_arch = "x86_64")]
fn fetch_atomic_base() {
    let safe = |regs, imm| {
        let mut op = word(0xdb, imm);
        op.regs = regs;
        ubpf_jit_safe(core::iter::once(op))
    };
    assert!(!safe(0x10, 1));
    assert!(safe(0x11, 1) && safe(0x10, 0xe1) && safe(0x10, 0xf1));
}

#[test]
fn poison_only_rewrites_helper_calls() {
    let poison = 0xbad2310;
    let payload = 0xdeadbeefu32 as i32;
    let mut code = [
        word(0x18, 0xcafebabeu32 as i32),
        word(0, payload),
        word(0x85, poison),
        word(0x85, poison),
    ];
    code[2].regs = 2 << (4 * u8::from(cfg!(target_endian = "little")));
    neutralize(&mut code);
    assert_eq!((code[0].code, code[1].imm), (0x18, payload));
    assert_eq!(
        (code[2].code, code[2].src(), code[2].imm),
        (0x85, 2, poison)
    );
    assert_eq!(code[3].code, 0x95);
}
