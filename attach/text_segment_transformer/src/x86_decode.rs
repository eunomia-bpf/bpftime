// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Allocation-free x86-64 scan and trampoline slot encoding. Length and safety are
//! independent: knowing where an instruction ends does not imply it preserves the syscall number.

use bpftime_attach_common::modrm_end;

pub(super) const COUNT: usize = 512;
pub(super) const SLOT: usize = 16;
pub(super) const PAGE: usize = 4096;
pub(super) const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(PAGE);

pub(super) fn fill_slots(page: &mut [u8; LOW_SIZE], jump: &[u8; 13]) {
    let (slots, common) = page.split_at_mut(COUNT * SLOT);
    for (nr, slot) in slots.as_chunks_mut::<SLOT>().0.iter_mut().enumerate() {
        // mov $nr, %eax; push %rax; jmp common
        slot.fill(0x90);
        (slot[0], slot[5], slot[6]) = (0xb8, 0x50, 0xe9);
        slot[1..5].copy_from_slice(&(nr as u32).to_le_bytes());
        slot[7..11].copy_from_slice(&(((COUNT - nr) * SLOT - 11) as u32).to_le_bytes());
    }
    common[..12].copy_from_slice(&jump[1..]);
}

#[derive(Debug, PartialEq, Eq)]
enum Effect {
    Syscall,
    MovImm32,
    Preserve,
    Invalidate,
}
use Effect::*;

fn decode(code: &[u8]) -> Option<(usize, Effect)> {
    let code = &code[..code.len().min(15)];
    let (mut i, mut p66, mut p67, mut pf2, mut rex) = (0, false, false, false, 0);
    // Only the last REX immediately before the opcode takes effect.
    let mut b = *code.first()?;
    while b & 0xe7 == 0x26 || matches!(b, 0x40..=0x4f | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3) {
        (p66, p67, pf2) = (p66 | (b == 0x66), p67 | (b == 0x67), pf2 | (b == 0xf2));
        rex = if b & 0xf0 == 0x40 { b } else { 0 };
        i += 1;
        b = *code.get(i)?;
    }
    i += 1;

    // REX2 selects the primary or 0F map. Its extra register bits make
    // ordinary REX operand checks insufficient, so always invalidate.
    let (rex2, next) = (b == 0xd5, code.get(i).copied());
    let (map, extra) = match b {
        0xd5 => (next? >> 7, 2),
        0xc5 => (1, 2),
        0x62 => (next? & 7, 4),
        0xc4 | 0x8f if b == 0xc4 || next? & 31 >= 8 => (next? & 31, 3),
        0x0f if matches!(next?, 0x38 | 0x3a) => (2 + u8::from(next? == 0x3a), 2),
        0x0f => (1, 1),
        _ => (0, 0),
    };
    rex = if rex2 { next? } else { rex };
    i += extra;
    let (op, m) = (*code.get(i - 1)?, code.get(i).copied().unwrap_or(0));
    let (mut effect, wide) = (Invalidate, rex & 8 != 0);
    let immz = if p66 && !wide { 2 } else { 4 };
    // VEX/EVEX and XOP may use GPRs via vvvv or implicit operands.
    // Consume the entire encoding but never carry a candidate across one.
    let (modrm, imm) = if !rex2 && extra > 1 {
        let evex_imm = if code.get(i - 3).is_some_and(|byte| byte & 0x83 == 1) {
            2
        } else {
            4
        };
        match (map, op) {
            (1, 0x77) => (false, 0),
            (1, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) | (3 | 8, _) => (true, 1),
            // APX immediate shifts, arithmetic and conditional TEST.
            (4, 0x24 | 0x2c | 0x6b | 0x80 | 0x83 | 0xc0 | 0xc1) => (true, 1),
            (4, 0xf6) if m & 0x38 == 0 => (true, 1),
            (4, 0x69 | 0x81 | 0xf7) if op != 0xf7 || m & 0x38 == 0 => (true, evex_imm),
            (7 | 10, _) => (true, 4),
            _ => (true, 0),
        }
    } else if map == 1 {
        // All 0F instructions are barriers, including group 7, MSR and
        // counter accesses, CMPXCHG, byte operands (AH), and XSAVE forms.
        match op {
            0x05 | 0x34 if i == 2 => return Some((i, Syscall)),
            0x04..=0x0c | 0x0e | 0x25 | 0x27 | 0x30..=0x37 | 0x39 | 0x3b..=0x3f => (false, 0),
            0x77 | 0x7a | 0x7b | 0xa0..=0xa2 | 0xa8..=0xaa | 0xc8..=0xcf => (false, 0),
            0x20..=0x23 => (false, 1), // CR/DR moves ignore the ModRM mode bits
            0x80..=0x8f => (false, 4),
            0x0f | 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => (true, 1),
            0x78 if p66 || pf2 => (true, 2), // SSE4a EXTRQ / INSERTQ
            _ => (true, 0),
        }
    } else {
        // Only pass known-safe argument setup through to the next syscall.
        // In particular, byte operands, memory addressing, groups, x87 and
        // control transfers need no speculative register-effect decoding.
        let ext = rex & 1 != 0;
        let ok = m >= 0xc0 && (m & 7 != 0 || ext) && (m & 0x38 != 0 || rex & 4 != 0);
        effect = match op {
            0x90 if !ext => Preserve, // REX.B selects XCHG with R8
            0xb8..=0xbf if op != 0xb8 || ext => Preserve,
            0xb8 if !p66 && !wide => MovImm32,
            0xc7 if m == 0xc0 && !ext && immz == 4 => MovImm32,
            0x31 | 0x33 | 0x89 | 0x8b if ok => Preserve,
            _ => Invalidate,
        };
        match op {
            0x00..=0x3f if op & 7 <= 5 => (op & 7 <= 3, [0, 0, 0, 0, 1, immz][(op & 7) as usize]),
            0xf6 | 0xf7 if m & 0x38 <= 8 => (true, if op == 0xf6 { 1 } else { immz }),
            0x63 | 0x84..=0x8f | 0xd0..=0xd3 | 0xd8..=0xdf | 0xf6 | 0xf7 | 0xfe | 0xff => (true, 0),
            0x68 | 0xa9 => (false, immz),
            0x69 | 0x81 | 0xc7 => (true, immz),
            0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => (true, 1),
            0x6a | 0x70..=0x7f | 0xa8 | 0xb0..=0xb7 | 0xcd | 0xe0..=0xe7 | 0xeb => (false, 1),
            0xa1 if rex2 => (false, 8), // JMPABS
            0xa0..=0xa3 => (false, if p67 { 4 } else { 8 }),
            0xb8..=0xbf => (false, if wide { 8 } else { immz }),
            0xc2 | 0xca => (false, 2),
            0xc8 => (false, 3),
            0xe8 | 0xe9 => (false, 4),
            _ => (false, 0), // single-byte or reserved in long mode
        }
    };

    // Both the transformer and the trap decoder reject truncated SIBs and displacements.
    let len = if modrm { modrm_end(code, i)? } else { i } + imm;
    (len <= code.len()).then_some((len, if rex2 { Invalidate } else { effect }))
}

// Offsets are relative to this window. End the read borrow before either store.
type Patch = (usize, Option<(usize, u32)>);
pub(super) fn next_patch(code: &[u8], base: usize, skip: *const u8) -> Option<Patch> {
    let (mut candidate, mut offset) = (None, 0);
    while offset < code.len() {
        let rest = &code[offset..];
        // Resynchronize on an overlong encoding, never on a truncated tail.
        let (size, effect) =
            decode(rest).or_else(|| (rest.len() >= 15).then_some((1, Invalidate)))?;
        candidate = match effect {
            Syscall if rest.as_ptr() != skip && (base == 0 || candidate.is_some()) => {
                return Some((offset, candidate));
            }
            MovImm32 if base != 0 => {
                let n = u32::from_le_bytes(*rest.get(..size)?.last_chunk()?) as usize;
                let s = u32::try_from(base.saturating_add(n.saturating_mul(SLOT)))
                    .ok()
                    .filter(|_| n < COUNT);
                s.map(|s| (offset + size - 4, s))
            }
            Preserve => candidate,
            _ => None,
        };
        offset += size;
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
    fn encodes_low_trampoline_slots() {
        let jump = [0x50, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0xe0];
        let mut page = [0u8; LOW_SIZE];
        fill_slots(&mut page, &jump);
        assert_eq!(page[0], 0xb8);
        assert_eq!(&page[SLOT..SLOT + 5], &[0xb8, 1, 0, 0, 0]);
        assert_eq!(&page[COUNT * SLOT..COUNT * SLOT + 12], &jump[1..]);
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
        assert_eq!(next_patch(&[0xb8, 0x0f, 5], 0, core::ptr::null()), None);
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
            &[0x67, 0xd5, 0x00, 0xa1, 1, 2, 3, 4, 5, 6, 7, 8],
            &[0x62, 0xf4, 0x7c, 0x18, 0x83, 0xc1, 5],
            &[0x62, 0xf4, 0x7d, 0x18, 0x81, 0xc1, 1, 2],
            &[0x8f, 0x00],
            &[0xf6, 0xc0, 1],
            &[0xf6, 0xd0],
            &[0xf7, 0xc0, 1, 2, 3, 4],
            &[0xf7, 0xd0],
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
        // An out-of-range syscall number clears the candidate without aborting the scan.
        let high_nr = [&[0xb8, 0, 2, 0, 0][..], &STUB].concat();
        assert_eq!(scan(&high_nr), Some((10, Some((6, 0x10270)))));
        assert_eq!(next_patch(&STUB, usize::MAX - 8, core::ptr::null()), None);
    }
}
