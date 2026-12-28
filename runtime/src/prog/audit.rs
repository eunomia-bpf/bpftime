// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub(crate) use bpftime_vm::Insn;
use core::borrow::Borrow;

// The second LDDW word is payload even when it resembles an instruction.
// Enumerate before skipping it so rejections retain their original PC.
fn opcodes<T: Borrow<Insn>>(words: impl Iterator<Item = T>) -> impl Iterator<Item = (usize, T)> {
    let mut payload = false;
    words.enumerate().filter(move |(_, i)| {
        let next = !payload && i.borrow().code == 0x18;
        !core::mem::replace(&mut payload, next)
    })
}

// LDDW pseudo map fd (1) and map value (2) both retain the map.
pub fn map_fds(words: impl Iterator<Item = Insn>, values: bool) -> impl Iterator<Item = i32> {
    opcodes(words).filter_map(move |(_, i)| {
        (i.code == 0x18 && (i.src() == 1 || values && i.src() == 2)).then_some(i.imm)
    })
}

// Only the program's private instruction copy is rewritten, before any audit.
pub fn neutralize(code: &mut [Insn]) {
    for (_, i) in opcodes(code.iter_mut()) {
        if (i.code, i.src(), i.imm) == (0x85, 0, 0xbad2310) {
            *i = bpftime_vm::insn(0x95, 0, 0, 0);
        }
    }
}

// Return the first rejected PC (or the instruction count) and async eligibility.
pub(crate) fn inspect(
    insns: impl ExactSizeIterator<Item = Insn>,
    signal: bool,
    admitted: impl Fn(u32) -> bool,
) -> (usize, u8) {
    // Bits: 1 = async-eligible, 2 = tail-call, 4 = needs-stack.
    let mut rejected = insns.len();
    let mut bits = u8::from(rejected != 0);
    for (pc, call) in opcodes(insns) {
        // CALLX ends the ordinary audit but cannot enter a signal callback.
        match (call.code, call.src()) {
            (0x8d, _) => return (if signal { rejected.min(pc) } else { rejected }, 0),
            (0x85, 0) => {}
            (0x85, _) if signal => return (rejected.min(pc), bits),
            _ => continue,
        }
        if pc < rejected && !admitted(call.imm as u32) {
            rejected = pc;
        }
        match call.imm {
            12 => bits |= 6,
            4 | 112..=115 => bits |= 4,
            // Target mutation, stack walks and unforwarded identity or TLS.
            15 | 27 | 36 | 58 | 67 | 80 | 109 | 117 | 125 | 183 | 184 | 186 | 187 => bits &= !1,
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
    for (id, pc) in [(109, 1), (7, 3)] {
        let code = [word(0xb7, 0), word(0x85, id), word(0x95, 0)];
        assert_eq!(inspect(code.into_iter(), false, |id| id == 7).0, pc);
    }
    let program = || [word(0x18, 0), word(0x8d, 0), word(0x85, 12)].into_iter();
    assert_eq!(inspect(program(), false, |_| true), (3, 7));
    assert_eq!(inspect(program(), true, |_| false), (2, 7));
    let indirect = || [word(0x8d, 0), word(0x85, -1)].into_iter();
    assert_eq!(inspect(indirect(), false, |_| true), (2, 0));
    assert_eq!(inspect(indirect(), true, |_| true), (0, 0));

    let audit = |op| inspect([op, word(0x95, 0)].into_iter(), false, |_| true).1;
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
