// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[repr(C)]
#[derive(Default)]
pub(crate) struct Insn {
    code: u8,
    regs: u8,
    off: i16,
    pub(crate) imm: i32,
}

impl Insn {
    fn src(&self) -> u8 {
        let shift = if cfg!(target_endian = "little") { 4 } else { 0 };
        (self.regs >> shift) & 15
    }
}

// LDDW pseudo map fd (1) and map value (2) both retain the map.
// Its second word is payload even when it resembles an instruction.
pub fn map_fds(mut words: impl Iterator<Item = Insn>, values: bool) -> impl Iterator<Item = i32> {
    core::iter::from_fn(move || loop {
        let i = words.next()?;
        if i.code == 0x18 {
            words.next();
            if i.src() == 1 || (values && i.src() == 2) {
                return Some(i.imm);
            }
        }
    })
}

// Only the program's private instruction copy is rewritten, before any audit.
pub fn neutralize(code: &mut [Insn], notify: impl Fn(usize)) {
    let mut words = code.iter_mut().enumerate();
    while let Some((pc, i)) = words.next() {
        if i.code == 0x18 {
            words.next(); // LDDW payload
        } else if i.code == 0x85 && i.src() == 0 && i.imm == 0xbad2310 {
            *i = Insn {
                code: 0x95,
                ..Insn::default()
            };
            notify(pc);
        }
    }
}

const REGISTERED: u8 = 1;
const SIGNAL_SAFE: u8 = 2;

pub fn registered(safe: bool) -> u8 {
    REGISTERED | (u8::from(safe) * SIGNAL_SAFE)
}

// Return the first rejected PC (or the instruction count) and async eligibility.
pub(crate) fn inspect(
    insns: impl ExactSizeIterator<Item = Insn>,
    flags: &[u8],
    signal: bool,
    llvm: bool,
) -> (usize, u8) {
    const ELIGIBLE: u8 = 1;
    const TAIL_CALL: u8 = 2;
    const NEEDS_STACK: u8 = 4;
    let required = if signal { SIGNAL_SAFE } else { REGISTERED };
    let mut rejected = insns.len();
    let mut bits = if insns.len() == 0 { 0 } else { ELIGIBLE };
    let mut words = insns.enumerate();
    while let Some((pc, call)) = words.next() {
        match call.code {
            0x18 => {
                words.next(); // LDDW payload
                continue;
            }
            // CALLX ends the ordinary audit but cannot enter a signal callback.
            0x8d => return (if signal { rejected.min(pc) } else { rejected }, 0),
            0x85 => (),
            _ => continue,
        }
        let src = call.src();
        let allowed = match src {
            0 => flags
                .get(call.imm as usize)
                .is_some_and(|f| f & required != 0),
            1 => !signal || llvm,
            _ => !signal,
        };
        if !allowed {
            rejected = rejected.min(pc);
        }
        if src != 0 {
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
    (rejected, bits)
}

// Return the rejected PC, count on success or -1 if host JIT is unavailable.
pub fn validate(
    words: impl ExactSizeIterator<Item = Insn> + Clone,
    helpers: &[u8],
    signal: bool,
    vm: Option<&[u8]>,
    external: bool,
) -> (i64, u8) {
    if external {
        return (-1, 0); // AOT and device code cannot enter host JIT or traps.
    }
    // Only LLVM distinguishes local calls from helpers in signal programs.
    let llvm = matches!(vm, Some(b"llvm"));
    let (pc, bits) = inspect(words.clone(), helpers, signal, llvm);
    let fallback = match vm {
        Some(b"ubpf") => pc == words.len() && !ubpf_jit_safe(words),
        _ => signal && !llvm,
    };
    (if fallback { -1 } else { pc as i64 }, bits)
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
        assert_eq!(inspect(code.into_iter(), &flags, false, false).0, pc);
    }
    let program = || [word(0x18, 0), word(0x8d, 0), word(0x85, 12)].into_iter();
    assert_eq!(inspect(program(), &[1; 13], false, false), (3, 7));
    assert_eq!(inspect(program(), &[1; 13], true, false), (2, 7));
    let indirect = || [word(0x8d, 0), word(0x85, -1)].into_iter();
    assert_eq!(inspect(indirect(), &[], false, false), (2, 0));
    assert_eq!(inspect(indirect(), &[], true, true), (0, 0));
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
    neutralize(&mut code, |pc| assert_eq!(pc, 3));
    assert_eq!((code[0].code, code[1].imm), (0x18, payload));
    assert_eq!(
        (code[2].code, code[2].src(), code[2].imm),
        (0x85, 2, poison)
    );
    assert_eq!(code[3].code, 0x95);
}
