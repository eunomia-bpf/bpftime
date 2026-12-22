//! Decode supported instruction lengths and relocate complete instruction windows.
//! A successful decode describes the layout needed for relocation. It does not
//! certify that every operand or prefix combination is legal on the host.

macro_rules! any_opcode {
    ($op:expr, $($pat:pat_param)|+) => {
        $(matches!($op, $pat))|+
    };
}

use crate::{delta, window, write, Error, Result};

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
    if *p >= 15 {
        return Err(Error::Unsupported);
    }
    let v = *b.get(*p).ok_or(Error::Invalid)?;
    *p += 1;
    Ok(v)
}

/// Length decoding uses an allowlist; unknown/reserved maps and XOP are rejected.
pub fn decode(b: &[u8]) -> Result<Instruction> {
    let mut p = 0;
    let (mut op, op16, addr32, mut rexw) = prefixes(b, &mut p)?;
    let mut map = 0;
    let mut vector = false;
    let mut broadcast = false;
    match op {
        0x0f => {
            map = 1;
            op = byte(b, &mut p)?;
            if op == 0x38 || op == 0x3a {
                map = if op == 0x38 { 2 } else { 3 };
                op = byte(b, &mut p)?;
            }
        }
        0xc5 => {
            byte(b, &mut p)?;
            map = 1;
            vector = true;
            op = byte(b, &mut p)?;
        }
        0xc4 => {
            let m = byte(b, &mut p)?;
            let w = byte(b, &mut p)?;
            map = m & 31;
            rexw = w & 128 != 0;
            vector = true;
            op = byte(b, &mut p)?;
        }
        0x62 => {
            let m = byte(b, &mut p)?;
            let w = byte(b, &mut p)?;
            let v = byte(b, &mut p)?;
            if m & 12 != 0 || w & 4 == 0 || v & 0x60 == 0x60 {
                return Err(Error::Unsupported);
            }
            map = m & 7;
            broadcast = w == 0x7d && v & 0x10 == 0;
            rexw = w & 128 != 0;
            vector = true;
            op = byte(b, &mut p)?;
        }
        _ => {}
    }
    let os = if op16 && !rexw { 2 } else { 4 };
    let (i, modrm, imm) = operands(op, map, os, addr32, rexw, vector, broadcast)?;
    let (i, imm) = if modrm {
        addressing(b, &mut p, (map, op), (os, addr32), i, imm)?
    } else {
        (i, imm)
    };
    finish(i, p, imm, map, b.len())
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
        if p != opcode_len {
            return Err(Error::Unsupported);
        }
        i.displacement = p;
        i.width = imm;
    }
    p += imm;
    if p == 0 || p > 15 {
        return Err(Error::Unsupported);
    }
    if p > available {
        return Err(Error::Invalid);
    }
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
            _ if plain(op) => {}
            0x63 | 0x8d | 0x8f | 0xfe | 0xff | 0xf6 | 0xf7 => modrm = true,
            0x68 => imm = os,
            0x69 | 0x81 | 0xc7 => {
                modrm = true;
                imm = os;
            }
            0x6a | 0xa8 | 0xb0..=0xb7 => imm = 1,
            0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => {
                modrm = true;
                imm = 1;
            }
            0x70..=0x7f => {
                i.relative = Relative::Cond(op & 15);
                imm = 1;
            }
            0xa0..=0xa3 => imm = if addr32 { 4 } else { 8 },
            0xa9 => imm = os,
            0xb8..=0xbf => imm = if rexw { 8 } else { os },
            0xc2 => {
                imm = 2;
                i.terminal = true;
            }
            0xc3 => i.terminal = true,
            0xe8 => {
                i.relative = Relative::Call;
                imm = 4;
            }
            0xe9 | 0xeb => {
                i.relative = Relative::Jump;
                imm = if op == 0xeb { 1 } else { 4 };
                i.terminal = true;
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

            _ if extended(op) => {
                modrm = true;
                if matches!(op, 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6) {
                    imm = 1;
                }
                // AMD immediate forms of EXTRQ/INSERTQ are not ordinary ModRM instructions.
                if matches!(op, 0x78 | 0x79) {
                    return Err(Error::Unsupported);
                }
            }
            _ => return Err(Error::Unsupported),
        }
    } else if map == 2 || map == 3 {
        // Only well-understood SSE/AVX maps; newer/reserved opcode spaces fail closed.
        let known = if map == 2 {
            any_opcode!(
                op,
                0x00..=0x0b
                    | 0x17
                    | 0x1c..=0x1e
                    | 0x20..=0x25
                    | 0x28..=0x2b
                    | 0x30..=0x35
                    | 0x37..=0x41
                    | 0x58
                    | 0xdb..=0xdf
                    | 0xf0..=0xf7
            )
        } else {
            any_opcode!(
                op,
                0x08..=0x0f
                    | 0x14..=0x17
                    | 0x20..=0x22
                    | 0x40..=0x42
                    | 0x44
                    | 0x60..=0x63
                    | 0xcc
                    | 0xdf
            )
        };
        // EVEX.66.0F38.W0 7A broadcasts a byte from a general register.
        if !(known || (broadcast && map == 2 && op == 0x7a)) {
            return Err(Error::Unsupported);
        }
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
    let (n, pos, out) = layout(src, minimum, &mut plan)?;
    let mut block = Block {
        bytes: [0; 256],
        len: out,
        consumed: pos,
    };
    // Reserve five bytes for the jump back to the unmodified code.
    if out > 251 {
        return Err(Error::Capacity);
    }
    let steps = plan.get(..n).ok_or(Error::Capacity)?;
    let mut k = 0;
    loop {
        let step = *steps.get(k).ok_or(Error::Invalid)?;
        emit(src, pc, dst, &mut block, steps, step)?;
        k += 1;
        if k == n {
            return Ok(block);
        }
    }
}

fn boundary(steps: &[Step], offset: u64) -> Result<usize> {
    for &Step(old, new) in steps {
        if old as u64 == offset {
            return Ok(new);
        }
    }
    Err(Error::Unsupported)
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
            if i.relative == Relative::Rip {
                return Err(Error::Unsupported);
            }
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
        if n == 32 {
            return Err(Error::Capacity);
        }
        let i = decode(src.get(pos..).ok_or(Error::Invalid)?)?;
        plan[n] = Step(pos, out);
        n += 1;
        pos += i.len;
        out += expanded(i);
        if pos >= minimum {
            break;
        }
        if i.terminal {
            return Err(Error::Unsupported);
        }
    }
    Ok((n, pos, out))
}

pub use crate::validator::x86 as validate;

fn prefixes(b: &[u8], p: &mut usize) -> Result<(u8, bool, bool, bool)> {
    let mut seen = 0u8;
    loop {
        let op = byte(b, p)?;
        let group = match op {
            0xf0 => return Err(Error::Unsupported),
            0xf2 | 0xf3 => 1,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => 2,
            0x66 => 4,
            0x67 => 8,
            0x40..=0x47 => 16,
            0x48..=0x4f => 32,
            0xc4 | 0xc5 | 0x62 if seen & 0x35 != 0 => return Err(Error::Unsupported),
            _ => return Ok((op, seen & 4 != 0, seen & 8 != 0, seen & 32 != 0)),
        };
        // A REX prefix must be last. Accept at most one prefix per group.
        if seen >= 16 || seen & group != 0 {
            return Err(Error::Unsupported);
        }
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
) -> Result<(Instruction, usize)> {
    let m = byte(b, p)?;
    if (map == 2) & (op == 0x7a) & (m < 0xc0) {
        return Err(Error::Unsupported);
    }
    let ext = (m >> 3) & 7;
    if (map == 1) & (op == 0x1f) & (ext != 0) {
        return Err(Error::Unsupported);
    }
    if map == 0 {
        // Copying FF /2 or /3 would push the trampoline PC as the return link.
        if (op == 0xff) & (m & 0x30 == 0x10) {
            return Err(Error::Unsupported);
        }
        if (any_opcode!(op, 0x8f | 0xc6 | 0xc7) & (ext != 0))
            | ((op == 0x8d) & (m >= 0xc0))
            | ((op == 0xfe) & (ext > 1))
            | ((op == 0xff) & ((ext == 7) | ((ext == 5) & (m >= 0xc0))))
        {
            return Err(Error::Unsupported);
        }
        if (op == 0xf6 || op == 0xf7) && ext <= 1 {
            imm = if op == 0xf6 { 1 } else { os };
        }
        if op == 0xff && matches!(ext, 4 | 5) {
            i.terminal = true;
        }
    }
    let mode = m >> 6;
    let rm = m & 7;
    let mut disp = 0;
    if mode != 3 && rm == 4 {
        let sib = byte(b, p)?;
        if mode == 0 && sib & 7 == 5 {
            disp = 4;
        }
    }
    if mode == 0 && rm == 5 {
        disp = 4;
        // Address-size override uses EIP-relative addressing in long mode too.
        if addr32 {
            return Err(Error::Unsupported);
        }
        i.relative = Relative::Rip;
        i.displacement = *p;
        i.width = 4;
    }
    if mode == 1 {
        disp = 1;
    }
    if mode == 2 {
        disp = 4;
    }
    *p += disp;
    Ok((i, imm))
}

fn plain(op: u8) -> bool {
    any_opcode!(
        op,
        0x50..=0x5f
            | 0x90 | 0x98 | 0x99
            | 0x9b..=0x9f
            | 0xa4..=0xa7
            | 0xaa..=0xaf
            | 0xc9
            | 0xf5
            | 0xf8..=0xfd
    )
}

fn extended(op: u8) -> bool {
    any_opcode!(
        op,
        0x10..=0x1f
            | 0x28..=0x2f
            | 0x40..=0x76
            | 0x78..=0x7f
            | 0x90..=0x9f
            | 0xa3..=0xa7
            | 0xab..=0xc7
            | 0xd0..=0xff
    )
}
