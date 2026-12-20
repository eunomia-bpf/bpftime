// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[repr(C)]
#[derive(Default)]
pub(crate) struct Insn {
    code: u8,
    regs: u8,
    off: i16,
    imm: i32,
}

impl Insn {
    fn src(&self) -> u8 {
        let shift = if cfg!(target_endian = "little") { 4 } else { 0 };
        (self.regs >> shift) & 15
    }
}

// LDDW pseudo map fd (1) and map value (2) both retain the map.
// Its second word is payload even when it resembles an instruction.
pub fn references_map(mut words: impl Iterator<Item = Insn>, fd: i32) -> bool {
    while let Some(i) = words.next() {
        if i.code == 0x18 {
            if matches!(i.src(), 1 | 2) && i.imm == fd {
                return true;
            }
            words.next();
        }
    }
    false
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

impl crate::ffi::ProgState {
    pub(crate) fn register(&mut self, id: u32, safe: bool) {
        if let Some(slot) = self.helpers.get_mut(id as usize) {
            self.signal_ready = false;
            *slot = REGISTERED | (u8::from(safe) * SIGNAL_SAFE);
        }
    }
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

#[test]
fn call_admission() {
    let word = |code, imm| Insn {
        code,
        regs: 0,
        off: 0,
        imm,
    };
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
