//! Decode supported instruction lengths and relocate complete instruction windows.
//! A successful decode describes the layout needed for relocation. It does not
//! certify that every operand or prefix combination is legal on the host.

macro_rules! any_opcode {
    ($op:expr, $($pat:pat_param)|+) => {
        $(matches!($op, $pat))|+
    };
}

macro_rules! check {
    ($ok:expr, $e:expr) => {
        if !$ok {
            return Err($e);
        }
    };
}
use super::{delta, window, write, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relative {
    None,
    Rip,
    Call,
    Jump,
    Cond(u8),
}

#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    pub len: usize,
    /// Byte offset of the relative operand from the start of the instruction.
    pub displacement: usize,
    /// Relative operand size in bytes, zero when no displacement needs relocation.
    pub width: usize,
    pub relative: Relative,
    /// Stop extending a patch window past an unconditional transfer.
    pub terminal: bool,
}

fn byte(b: &[u8], p: &mut usize) -> Result<u8> {
    check!(*p < 15, Error::Unsupported);
    let v = *b.get(*p).ok_or(Error::Invalid)?;
    *p += 1;
    Ok(v)
}

pub(crate) type ModRm = (u8, u8, i32, usize);
#[derive(Clone, Copy)]
pub(crate) struct Meta {
    pub ins: Instruction,
    pub op: u8,
    pub map: u8,
    pub rex: u8,
    pub vex: bool,
    pub modrm: Option<ModRm>,
}

/// Length decoding uses an allowlist; unknown/reserved maps and XOP are rejected.
pub fn decode(b: &[u8]) -> Result<Instruction> {
    Ok(decode_meta(b, false)?.ins)
}

pub(crate) fn decode_meta(b: &[u8], allow_lock: bool) -> Result<Meta> {
    let mut p = 0;
    let (mut op, op16, addr32, rex) = prefixes(b, &mut p, allow_lock)?;
    let mut rexw = rex & 8 != 0;
    let (mut map, mut vector, mut broadcast) = (0, false, false);
    if matches!(op, 0x0f | 0xc5 | 0xc4 | 0x62) {
        match op {
            0x0f => {
                map = 1;
                op = byte(b, &mut p)?;
                if matches!(op, 0x38 | 0x3a) {
                    (map, op) = (if op == 0x38 { 2 } else { 3 }, byte(b, &mut p)?);
                }
            }
            0xc5 => {
                byte(b, &mut p)?;
                (map, vector, op) = (1, true, byte(b, &mut p)?);
            }
            0xc4 => {
                let (m, w) = (byte(b, &mut p)?, byte(b, &mut p)?);
                (map, rexw, vector, op) = (m & 31, w & 128 != 0, true, byte(b, &mut p)?);
            }
            _ => {
                let (m, w, v) = (byte(b, &mut p)?, byte(b, &mut p)?, byte(b, &mut p)?);
                check!(
                    m & 12 == 0 && w & 4 != 0 && v & 0x60 != 0x60,
                    Error::Unsupported
                );
                (map, broadcast, rexw, vector, op) = (
                    m & 7,
                    w == 0x7d && v & 0x10 == 0,
                    w & 128 != 0,
                    true,
                    byte(b, &mut p)?,
                );
            }
        }
    }
    let os = if op16 && !rexw { 2 } else { 4 };
    let (i, modrm, imm) = operands(op, map, os, addr32, rexw, vector, broadcast)?;
    let (i, imm, modrm) = if modrm {
        let (i, imm, mm) = addressing(b, &mut p, (map, op), (os, addr32), i, imm)?;
        (i, imm, Some(mm))
    } else {
        (i, imm, None)
    };
    let ins = finish(i, p, imm, map, b.len())?;
    Ok(Meta {
        ins,
        op,
        map,
        rex,
        vex: vector,
        modrm,
    })
}

fn finish(
    mut i: Instruction,
    mut p: usize,
    imm: usize,
    map: u8,
    available: usize,
) -> Result<Instruction> {
    if matches!(
        i.relative,
        Relative::Call | Relative::Jump | Relative::Cond(_)
    ) {
        // Operand-size-prefixed rel32 and branch-hint prefixes need separate rewrite rules.
        let opcode_len = if imm == 1 || map == 0 { 1 } else { 2 };
        check!(p == opcode_len, Error::Unsupported);
        i.displacement = p;
        i.width = imm;
    }
    p += imm;
    check!(p != 0 && p <= 15, Error::Unsupported);
    check!(p <= available, Error::Invalid);
    i.len = p;
    Ok(i)
}

fn operands(
    op: u8,
    map: u8,
    os: usize,
    addr32: bool,
    rexw: bool,
    vector: bool,
    broadcast: bool,
) -> Result<(Instruction, bool, usize)> {
    let (mut modrm, mut imm) = (false, 0);
    let mut i = Instruction {
        len: 0,
        displacement: 0,
        width: 0,
        relative: Relative::None,
        terminal: false,
    };
    if map == 0 {
        match op {
            _ if op <= 0x3f && op & 7 <= 3 => modrm = true,
            0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c => imm = 1,
            0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d => imm = os,
            _ if has(PLAIN, op) => {}
            0x63 | 0x8d | 0x8f | 0xfe | 0xff | 0xf6 | 0xf7 => modrm = true,
            0x68 => imm = os,
            0x69 | 0x81 | 0xc7 => (modrm, imm) = (true, os),
            0x6a | 0xa8 | 0xb0..=0xb7 => imm = 1,
            0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => (modrm, imm) = (true, 1),
            0x70..=0x7f => (i.relative, imm) = (Relative::Cond(op & 15), 1),
            0xa0..=0xa3 => imm = if addr32 { 4 } else { 8 },
            0xa9 => imm = os,
            0xb8..=0xbf => imm = if rexw { 8 } else { os },
            0xc2 => (imm, i.terminal) = (2, true),
            0xc3 => i.terminal = true,
            0xe8 => (i.relative, imm) = (Relative::Call, 4),
            0xe9 | 0xeb => {
                (i.relative, imm, i.terminal) =
                    (Relative::Jump, if op == 0xeb { 1 } else { 4 }, true)
            }
            0x84..=0x8b | 0xd0..=0xd3 => modrm = true,
            _ => return Err(Error::Unsupported),
        }
    } else if map == 1 && !vector && op & 0xf0 == 0x80 {
        i.relative = Relative::Cond(op & 15);
        imm = 4;
    } else if map == 1 {
        match op {
            0x31 | 0x32 | 0x33 | 0xa0 | 0xa1 | 0xa2 | 0xa8 | 0xa9 | 0xc8..=0xcf if !vector => {}
            0x77 => {}

            _ if has(EXT, op) => {
                modrm = true;
                if matches!(op, 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6) {
                    imm = 1;
                }
                // AMD immediate forms of EXTRQ/INSERTQ are not ordinary ModRM instructions.
                check!(!matches!(op, 0x78 | 0x79), Error::Unsupported);
            }
            _ => return Err(Error::Unsupported),
        }
    } else if map == 2 || map == 3 {
        // Only well-understood SSE/AVX maps; newer/reserved opcode spaces fail closed.
        let known = has(if map == 2 { M2 } else { M3 }, op);
        // EVEX.66.0F38.W0 7A broadcasts a byte from a general register.
        check!(
            known || (broadcast && map == 2 && op == 0x7a),
            Error::Unsupported
        );
        modrm = true;
        imm = if map == 3 { 1 } else { 0 };
    } else {
        return Err(Error::Unsupported);
    }
    Ok((i, modrm, imm))
}

/// Resolve a signed displacement relative to the end of the instruction.
/// Supply the same instruction bytes that produced the decoded layout.
pub fn target(bytes: &[u8], pc: u64, i: Instruction) -> Result<u64> {
    let d = bytes
        .get(i.displacement..i.displacement.checked_add(i.width).ok_or(Error::Range)?)
        .ok_or(Error::Invalid)?;
    let value = match i.width {
        1 => *d.first().ok_or(Error::Invalid)? as i8 as i64,
        4 => i32::from_le_bytes(d.try_into().map_err(|_| Error::Invalid)?) as i64,
        _ => return Err(Error::Invalid),
    };
    Ok(pc.wrapping_add(i.len as u64).wrapping_add(value as u64))
}

/// The first `len` bytes replace `consumed` input bytes. Short branches
/// can widen, so the two lengths need not agree.
#[derive(Clone)]
pub struct Block {
    pub bytes: [u8; 256],
    pub len: usize,
    pub consumed: usize,
}

// Corresponding instruction starts in the input and output byte streams.
#[derive(Clone, Copy)]
struct Step(usize, usize);

/// Expand short branches and remap internal branches only to original boundaries.
pub fn relocate(src: &[u8], pc: u64, dst: u64, minimum: usize) -> Result<Block> {
    if minimum == 0 {
        return Ok(Block {
            bytes: [0; 256],
            len: 0,
            consumed: 0,
        });
    }
    let mut plan = [Step(0, 0); 32];
    let (n, consumed, len) = layout(src, minimum, &mut plan)?;
    check!(len <= 251, Error::Capacity);
    let mut block = Block {
        bytes: [0; 256],
        len,
        consumed,
    };
    let steps = plan.get(..n).ok_or(Error::Capacity)?;
    for &step in steps {
        emit(src, pc, dst, &mut block, steps, step)?;
    }
    Ok(block)
}

fn boundary(steps: &[Step], offset: u64) -> Result<usize> {
    steps
        .iter()
        .find_map(|&Step(o, n)| (o as u64 == offset).then_some(n))
        .ok_or(Error::Unsupported)
}

fn emit(
    src: &[u8],
    pc: u64,
    dst: u64,
    block: &mut Block,
    steps: &[Step],
    Step(s, d): Step,
) -> Result<()> {
    let i = decode(src.get(s..).ok_or(Error::Invalid)?)?;
    let len = expanded(i);
    write(&mut block.bytes, d, window(src, s, i.len)?)?;
    if i.relative != Relative::None {
        let mut t = target(
            src.get(s..).ok_or(Error::Invalid)?,
            pc.wrapping_add(s as u64),
            i,
        )?;
        if t >= pc && t < pc.wrapping_add(block.consumed as u64) {
            check!(i.relative != Relative::Rip, Error::Unsupported);
            t = dst.wrapping_add(boundary(steps, t - pc)? as u64);
        }
        let displacement = if i.width == 1 {
            match i.relative {
                Relative::Jump => {
                    write(&mut block.bytes, d, &[0xe9])?;
                    1
                }
                Relative::Cond(c) => {
                    write(&mut block.bytes, d, &[0x0f, 0x80 | c])?;
                    2
                }
                _ => return Err(Error::Unsupported),
            }
        } else {
            i.displacement
        };
        let v = delta(t, dst.wrapping_add(d as u64).wrapping_add(len as u64), 32)? as i32;
        write(&mut block.bytes, d + displacement, &v.to_le_bytes())?;
    }
    Ok(())
}

fn expanded(i: Instruction) -> usize {
    match (i.relative, i.width) {
        (Relative::Jump, 1) => 5,
        (Relative::Cond(_), 1) => 6,
        _ => i.len,
    }
}

fn layout(src: &[u8], minimum: usize, plan: &mut [Step; 32]) -> Result<(usize, usize, usize)> {
    let (mut n, mut pos, mut out) = (0, 0, 0);
    loop {
        check!(n < 32, Error::Capacity);
        let i = decode(src.get(pos..).ok_or(Error::Invalid)?)?;
        plan[n] = Step(pos, out);
        n += 1;
        pos += i.len;
        out += expanded(i);
        if pos >= minimum {
            break;
        }
        check!(!i.terminal, Error::Unsupported);
    }
    Ok((n, pos, out))
}

pub use super::validator::x86 as validate;

fn prefixes(b: &[u8], p: &mut usize, allow_lock: bool) -> Result<(u8, bool, bool, u8)> {
    let (mut seen, mut rex) = (0u8, 0u8);
    loop {
        let op = byte(b, p)?;
        let group = match op {
            0xf0 if allow_lock => 1,
            0xf0 => return Err(Error::Unsupported),
            0xf2 | 0xf3 => 1,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => 2,
            0x66 => 4,
            0x67 => 8,
            0x40..=0x4f => {
                rex = op;
                16 | ((op & 8) << 2)
            }
            0xc4 | 0xc5 | 0x62 if seen & 0x35 != 0 => return Err(Error::Unsupported),
            _ => return Ok((op, seen & 4 != 0, seen & 8 != 0, rex)),
        };
        // A REX prefix must be last. Accept at most one prefix per group.
        check!(seen < 16 && seen & group == 0, Error::Unsupported);
        seen |= group;
    }
}

fn addressing(
    b: &[u8],
    p: &mut usize,
    (map, op): (u8, u8),
    (os, addr32): (usize, bool),
    mut i: Instruction,
    mut imm: usize,
) -> Result<(Instruction, usize, ModRm)> {
    let m = byte(b, p)?;
    let ext = (m >> 3) & 7;
    check!(
        !((map == 2) & (op == 0x7a) & (m < 0xc0)),
        Error::Unsupported
    );
    check!(
        !((map == 1) & (op == 0x1f) & (ext != 0)),
        Error::Unsupported
    );
    if map == 0 {
        // Copying FF /2 or /3 would push the trampoline PC as the return link.
        check!(!((op == 0xff) & (m & 0x30 == 0x10)), Error::Unsupported);
        let bad = (any_opcode!(op, 0x8f | 0xc6 | 0xc7) & (ext != 0))
            | ((op == 0x8d) & (m >= 0xc0))
            | ((op == 0xfe) & (ext > 1))
            | ((op == 0xff) & ((ext == 7) | ((ext == 5) & (m >= 0xc0))));
        check!(!bad, Error::Unsupported);
        if (op == 0xf6 || op == 0xf7) && ext <= 1 {
            imm = if op == 0xf6 { 1 } else { os };
        }
        if op == 0xff && matches!(ext, 4 | 5) {
            i.terminal = true;
        }
    }
    let mode = m >> 6;
    let rm = m & 7;
    let (mut disp, mut sib) = (0usize, 0u8);
    if mode != 3 && rm == 4 {
        sib = byte(b, p)?;
        if mode == 0 && sib & 7 == 5 {
            disp = 4;
        }
    }
    if mode == 0 && rm == 5 {
        disp = 4;
        check!(!addr32, Error::Unsupported);
        (i.relative, i.displacement, i.width) = (Relative::Rip, *p, 4);
    }
    disp = match mode {
        1 => 1,
        2 => 4,
        _ => disp,
    };
    let dval = match disp {
        1 => *b.get(*p).ok_or(Error::Invalid)? as i8 as i32,
        4 => i32::from_le_bytes(window(b, *p, 4)?.try_into().map_err(|_| Error::Invalid)?),
        _ => 0,
    };
    *p += disp;
    Ok((i, imm, (m, sib, dval, *p)))
}

pub(crate) fn has(t: [u64; 4], op: u8) -> bool {
    t[(op >> 6) as usize] & (1u64 << (op & 63)) != 0
}
const PLAIN: [u64; 4] = [0, 0xffff0000, 0x0000fcf0fb010000, 0x3f20000000000200];
const EXT: [u64; 4] = [
    0xff00ffff0000,
    0xff7fffffffffffff,
    0xfffff8f8ffff0000,
    0xffffffffffff00ff,
];
const M2: [u64; 4] = [0xffbf0f3f70800fff, 0x01000003, 0, 0x00ff0000f8000000];
const M3: [u64; 4] = [0x0000000700f0ff00, 0x0000000f00000017, 0, 0x80001000];
