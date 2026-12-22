// SPDX-License-Identifier: MIT
//! Allocation-free x86-64 scan. Length and safety are independent: knowing
//! where an instruction ends does not imply it preserves the syscall number.

#![forbid(unsafe_code)]
use crate::trampoline::COUNT;

pub(super) const SLOT: usize = 16;

#[derive(Debug, PartialEq, Eq)]
enum Effect {
    Syscall,
    MovImm32,
    Preserve,
    Invalidate,
}
use Effect::*;

// Long mode has the same ModRM/SIB displacement widths with 32-bit addresses.
fn modrm_end(code: &[u8], mut i: usize) -> Option<usize> {
    let m = *code.get(i)?;
    i += 1;
    if m >= 0xc0 {
        return Some(i);
    }
    let mut base = m & 7;
    if base == 4 {
        base = code.get(i)? & 7;
        i += 1;
    }
    let disp = match (m >> 6, base) {
        (0, 5) | (2, _) => 4,
        (1, _) => 1,
        _ => 0,
    };
    Some(i + disp)
}

fn decode(code: &[u8]) -> Option<(usize, Effect)> {
    let code = &code[..code.len().min(15)];
    let mut i = 0;
    let (mut word, mut addr32, mut f2) = (false, false, false);
    let mut rex = 0;
    // Only the last REX immediately before the opcode takes effect.
    loop {
        let b = *code.get(i)?;
        match b {
            0x66 => word = true,
            0x67 => addr32 = true,
            0xf2 => f2 = true,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0xf0 | 0xf3 | 0x40..=0x4f => {}
            _ => break,
        }
        rex = if b & 0xf0 == 0x40 { b } else { 0 };
        i += 1;
    }
    let lead = code[i];
    i += 1;
    let mut effect = Invalidate;
    // REX2 selects the primary or 0F map. Its extra register bits make
    // ordinary REX operand checks insufficient, so always invalidate.
    let rex2 = lead == 0xd5;
    let (map, prefix) = match lead {
        0xd5 => {
            rex = *code.get(i)?;
            (rex >> 7, 1)
        }
        0xc5 => (1, 1),
        0xc4 => (code.get(i)? & 31, 2),
        0x62 => (code.get(i)? & 7, 3),
        0x8f if code.get(i)? & 31 >= 8 => (code[i] & 31, 2),
        0x0f => match code.get(i)? {
            0x38 => (2, 1),
            0x3a => (3, 1),
            _ => (1, 0),
        },
        _ => (0, 0),
    };
    let op = if prefix != 0 || map != 0 {
        i += prefix + 1;
        *code.get(i - 1)?
    } else {
        lead
    };
    let wide = rex & 8 != 0;
    let immz = if word && !wide { 2 } else { 4 };
    // VEX/EVEX and XOP may use GPRs via vvvv or implicit operands.
    // Consume the entire encoding but never carry a candidate across one.
    let (modrm, imm) = if !rex2 && prefix != 0 {
        let imm = match map {
            1 if matches!(op, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) => 1,
            3 | 8 => 1,
            // APX immediate shifts, arithmetic and conditional TEST.
            4 if matches!(op, 0x24 | 0x2c | 0x6b | 0x80 | 0x83 | 0xc0 | 0xc1) => 1,
            4 if op == 0xf6 && code.get(i)? & 0x38 == 0 => 1,
            4 if matches!(op, 0x69 | 0x81) || (op == 0xf7 && code.get(i)? & 0x38 == 0) => {
                if code[i - 3] & 0x83 == 1 {
                    2
                } else {
                    4
                }
            }
            7 | 10 => 4,
            _ => 0,
        };
        (!(map == 1 && op == 0x77), imm)
    } else if map == 1 {
        // All 0F instructions are barriers, including group 7, MSR and
        // counter accesses, CMPXCHG, byte operands (AH), and XSAVE forms.
        match op {
            0x05 | 0x34 if i == 2 => {
                effect = Syscall;
                (false, 0)
            }
            0x04..=0x0c | 0x0e | 0x25 | 0x27 | 0x30..=0x37 | 0x39 | 0x3b..=0x3f => (false, 0),
            0x77 | 0x7a | 0x7b | 0xa0..=0xa2 | 0xa8..=0xaa | 0xc8..=0xcf => (false, 0),
            0x20..=0x23 => (false, 1), // CR/DR moves ignore the ModRM mode bits
            0x80..=0x8f => (false, 4),
            0x0f | 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => (true, 1),
            0x78 if word || f2 => (true, 2), // SSE4a EXTRQ / INSERTQ
            _ => (true, 0),
        }
    } else {
        // Only pass known-safe argument setup through to the next syscall.
        // In particular, byte operands, memory addressing, groups, x87 and
        // control transfers need no speculative register-effect decoding.
        let extended = rex & 1 != 0;
        match op {
            0x90 if !extended => effect = Preserve, // REX.B selects XCHG with R8
            0xb8..=0xbf if op != 0xb8 || extended => effect = Preserve,
            0xb8 if !word && !wide => effect = MovImm32,
            0xc7 if *code.get(i)? == 0xc0 && !extended && immz == 4 => effect = MovImm32,
            0x31 | 0x33 | 0x89 | 0x8b => {
                let m = *code.get(i)?;
                if m >= 0xc0 && (m & 7 != 0 || extended) && (m & 0x38 != 0 || rex & 4 != 0) {
                    effect = Preserve;
                }
            }
            _ => {}
        }
        match op {
            0x00..=0x3f if op & 7 <= 3 => (true, 0),
            0x00..=0x3f if op & 7 == 4 => (false, 1),
            0x00..=0x3f if op & 7 == 5 => (false, immz),
            0x63 | 0x84..=0x8f | 0xd0..=0xd3 | 0xd8..=0xdf | 0xfe | 0xff => (true, 0),
            0x68 | 0xa9 => (false, immz),
            0x69 | 0x81 | 0xc7 => (true, immz),
            0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => (true, 1),
            0x6a | 0x70..=0x7f | 0xa8 | 0xb0..=0xb7 | 0xcd | 0xe0..=0xe7 | 0xeb => (false, 1),
            0xa1 if rex2 => (false, 8), // JMPABS
            0xa0..=0xa3 => (false, if addr32 { 4 } else { 8 }),
            0xb8..=0xbf => (false, if wide { 8 } else { immz }),
            0xc2 | 0xca => (false, 2),
            0xc8 => (false, 3),
            0xe8 | 0xe9 => (false, 4),
            0xf6 | 0xf7 if code.get(i)? & 0x38 <= 8 => (true, if op == 0xf6 { 1 } else { immz }),
            0xf6 | 0xf7 => (true, 0),
            _ => (false, 0), // single-byte or reserved in long mode
        }
    };
    if modrm {
        i = modrm_end(code, i)?;
    }
    let len = i + imm;
    (len <= code.len()).then_some((len, if rex2 { Invalidate } else { effect }))
}

// Offsets are relative to this window. End the read borrow before either store.
type Patch = (usize, Option<(usize, u32)>);
pub(super) fn next_patch(code: &[u8], base: usize, skip: *const u8) -> Option<Patch> {
    let mut candidate = None;
    let mut rest = code;
    while !rest.is_empty() {
        let (size, effect) = match decode(rest) {
            Some(ins) => ins,
            // Resynchronize on an overlong encoding, never on a truncated tail.
            None if rest.len() >= 15 => (1, Invalidate),
            None => break,
        };
        let (ins, tail) = rest.split_at(size);
        rest = tail;
        match effect {
            Syscall => {
                let target = candidate.take();
                if ins.as_ptr() != skip && (base == 0 || target.is_some()) {
                    return Some((code.len() - rest.len() - size, target));
                }
            }
            MovImm32 if base != 0 => {
                let n = u32::from_le_bytes(*ins.last_chunk()?) as usize;
                let imm = code.len() - rest.len() - 4;
                candidate = (n < COUNT)
                    .then(|| base + n * SLOT)
                    .and_then(|addr| u32::try_from(addr).ok())
                    .map(|slot| (imm, slot));
            }
            Preserve => {}
            _ => candidate = None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const STUB: [u8; 7] = [0xb8, 39, 0, 0, 0, 0x0f, 5];
    fn scan(bytes: &[u8]) -> Option<Patch> {
        next_patch(bytes, 0x10000, core::ptr::null())
    }

    #[test]
    fn keeps_argument_moves_but_rejects_accumulator_accesses() {
        let stub = [
            0x48, 0xc7, 0xc0, 39, 0, 0, 0, 0x49, 0x89, 0xca, 0x90, 0x0f, 5,
        ];
        assert_eq!(scan(&stub), Some((11, Some((3, 0x10270)))));
        assert_eq!(next_patch(&stub, 0, core::ptr::null()), Some((11, None)));
        assert_eq!(next_patch(&stub, 0x10000, stub[11..].as_ptr()), None);
        for &op in &[
            &[0x49, 0x90][..],
            &[0x41, 0x90],
            &[0x89, 0xc1],
            &[0x31, 0xc0],
            &[0x0f, 0x30],
            &[0x0f, 0x31],
            &[0x0f, 0x32],
            &[0x0f, 0x33],
            &[0x0f, 0xa2],
            &[0x0f, 1, 0xf9],
            &[0x0f, 1, 0xee],
            &[0x0f, 1, 0xef],
            &[0x0f, 1, 0xd0],
            &[0x0f, 1, 0xd1],
            &[0x0f, 0xc7, 0x0b],
            &[0x0f, 0xb0, 0xcb],
            &[0x0f, 0xb1, 0xcb],
            &[0x0f, 0xb6, 0xf4],
            &[0x0f, 0xbe, 0xf4],
            &[0x0f, 0x94, 0xc4],
            &[0xc4, 0xe2, 0xf8, 0xf5, 0xcb],
        ] {
            let bytes = [&STUB[..5], op, &STUB[5..]].concat();
            assert_eq!(scan(&bytes), None, "{op:02x?}");
        }
    }

    #[test]
    fn resynchronizes_after_overlong_prefixes_but_ignores_a_truncated_operand() {
        let bytes = [&[0x66; 16][..], &[0x90], &STUB].concat();
        assert_eq!(scan(&bytes), Some((22, Some((18, 0x10270)))));
        let tail = [0xb8, 0x0f, 5];
        assert_eq!(next_patch(&tail, 0, core::ptr::null()), None);
    }

    #[test]
    fn skips_whole_instructions_before_a_later_syscall() {
        for &op in &[
            &[0xc5, 0xf8, 0x77][..],
            &[0xc5, 0xfd, 0x74, 0x0f],
            &[0xc4, 0xe3, 0x79, 0x0f, 0xc1, 5],
            &[0x62, 0xf1, 0x75, 0x48, 0xfe, 0xc2],
            &[0x66, 0x0f, 0x38, 0x00, 0xc1],
            &[0x66, 0x0f, 0x3a, 0x0f, 0xc1, 5],
            &[0x66, 0x0f, 0x78, 0xc0, 0x0f, 5],
            &[0xf2, 0x0f, 0x78, 0xc1, 0x0f, 5],
            &[0x0f, 0x0f, 0xc1, 0xbf],
            &[0x0f, 0x01, 0xf9],
            &[0x0f, 0xa7, 0xc0],
            &[0x0f, 0xc8],
            &[0x0f, 0x20, 0x25],
            &[0xd5, 0x10, 0xb8, 0x0f, 5, 0, 0],
            &[0x62, 0xf4, 0x7c, 0x18, 0x83, 0xc1, 5],
            &[0x60],
        ] {
            assert_eq!(decode(op), Some((op.len(), Invalidate)), "{op:02x?}");
            let n = op.len();
            assert_eq!(
                scan(&[op, &STUB].concat()),
                Some((n + 5, Some((n + 1, 0x10270))))
            );
            assert_eq!(next_patch(op, 0, core::ptr::null()), None);
        }
    }
}
