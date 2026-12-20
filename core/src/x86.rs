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
    pub displacement: usize,
    pub width: usize,
    pub relative: Relative,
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
    let (mut op16, mut addr32, mut rexw) = (false, false, false);
    let mut op;
    loop {
        op = byte(b, &mut p)?;
        match op {
            0x66 => {
                op16 = true;
                rexw = false;
            }
            0x67 => {
                addr32 = true;
                rexw = false;
            }
            0xf0 | 0xf2 | 0xf3 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => rexw = false,
            0x40..=0x4f => rexw = op & 8 != 0,
            _ => break,
        }
    }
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
            0x00..=0x3f if op & 7 <= 3 => modrm = true,
            0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c => imm = 1,
            0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d => imm = os,
            0x50..=0x5f
            | 0x90..=0x99
            | 0x9b..=0x9f
            | 0xa4..=0xa7
            | 0xaa..=0xaf
            | 0xc9
            | 0xf5
            | 0xf8..=0xfd => {}
            0x63 | 0x84..=0x8b | 0x8d | 0x8f | 0xd0..=0xd3 | 0xfe | 0xff => modrm = true,
            0x68 => imm = os,
            0x69 | 0x81 => {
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
            0xc7 => {
                modrm = true;
                imm = os;
            }
            0xe8 => {
                i.relative = Relative::Call;
                imm = 4;
            }
            0xe9 | 0xeb => {
                i.relative = Relative::Jump;
                imm = if op == 0xeb { 1 } else { 4 };
                i.terminal = true;
            }
            0xf6 | 0xf7 => modrm = true,
            _ => return Err(Error::Unsupported),
        }
    } else if map == 1 {
        match op {
            0x31 | 0x32 | 0x33 | 0xa0 | 0xa1 | 0xa2 | 0xa8 | 0xa9 | 0xc8..=0xcf if !vector => {}
            0x77 => {}
            0x80..=0x8f if !vector => {
                i.relative = Relative::Cond(op & 15);
                imm = 4;
            }
            0x10..=0x1f
            | 0x28..=0x2f
            | 0x40..=0x76
            | 0x78..=0x7f
            | 0x90..=0x9f
            | 0xa3..=0xa7
            | 0xab..=0xc7
            | 0xd0..=0xff => {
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
            matches!(op,0x00..=0x0b | 0x17 | 0x1c..=0x1e | 0x20..=0x25 | 0x28..=0x2b | 0x30..=0x35 | 0x37..=0x41 | 0x58 | 0xdb..=0xdf | 0xf0..=0xf7)
        } else {
            matches!(op,0x08..=0x0f | 0x14..=0x17 | 0x20..=0x22 | 0x40..=0x42 | 0x44 | 0x60..=0x63 | 0xcc | 0xdf)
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
    if modrm {
        let m = byte(b, &mut p)?;
        if map == 2 && op == 0x7a && m < 0xc0 {
            return Err(Error::Unsupported);
        }
        if map == 0 {
            if op == 0x8f && m & 0x38 != 0 {
                return Err(Error::Unsupported);
            }
            if op == 0xc7 && m == 0xf8 {
                return Err(Error::Unsupported);
            } // XBEGIN
            if (op == 0xf6 || op == 0xf7) && (m >> 3) & 7 <= 1 {
                imm = if op == 0xf6 { 1 } else { os };
            }
            if op == 0xff && matches!((m >> 3) & 7, 4 | 5) {
                i.terminal = true;
            }
        }
        let mode = m >> 6;
        let rm = m & 7;
        let mut disp = 0;
        if mode != 3 && rm == 4 {
            let sib = byte(b, &mut p)?;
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
            i.displacement = p;
            i.width = 4;
        }
        if mode == 1 {
            disp = 1;
        }
        if mode == 2 {
            disp = 4;
        }
        p += disp;
    }
    if matches!(
        i.relative,
        Relative::Call | Relative::Jump | Relative::Cond(_)
    ) {
        // Operand-size-prefixed rel32 and branch-hint prefixes need separate rewrite rules.
        if p != if imm == 1 || map == 0 { 1 } else { 2 } {
            return Err(Error::Unsupported);
        }
        i.displacement = p;
        i.width = imm;
    }
    p += imm;
    if p > 15 {
        return Err(Error::Unsupported);
    }
    if p > b.len() {
        return Err(Error::Invalid);
    }
    i.len = p;
    Ok(i)
}
pub fn target(bytes: &[u8], pc: u64, i: Instruction) -> Result<u64> {
    let d = bytes
        .get(i.displacement..i.displacement.checked_add(i.width).ok_or(Error::Range)?)
        .ok_or(Error::Invalid)?;
    let value = match i.width {
        1 => *d.first().ok_or(Error::Invalid)? as i8 as i64,
        4 => i32::from_le_bytes(d.try_into().map_err(|_| Error::Invalid)?) as i64,
        _ => return Err(Error::Invalid),
    };
    Ok(pc.wrapping_add(i.len as u64).wrapping_add_signed(value))
}
#[derive(Clone)]
pub struct Block {
    pub bytes: [u8; 256],
    pub len: usize,
    pub consumed: usize,
}
/// Expand short branches and remap internal branches only to original boundaries.
pub fn relocate(src: &[u8], pc: u64, dst: u64, minimum: usize) -> Result<Block> {
    let mut offsets = [0usize; 32];
    let mut outputs = [0usize; 32];
    let (mut n, mut pos, mut out) = (0, 0, 0);
    while pos < minimum {
        if n == 32 {
            return Err(Error::Capacity);
        }
        let i = decode(src.get(pos..).ok_or(Error::Invalid)?)?;
        *offsets.get_mut(n).ok_or(Error::Capacity)? = pos;
        *outputs.get_mut(n).ok_or(Error::Capacity)? = out;
        n += 1;
        pos += i.len;
        out += match (i.relative, i.width) {
            (Relative::Jump, 1) => 5,
            (Relative::Cond(_), 1) => 6,
            _ => i.len,
        };
        if i.terminal && pos < minimum {
            return Err(Error::Unsupported);
        }
    }
    let mut block = Block {
        bytes: [0; 256],
        len: out,
        consumed: pos,
    };
    if out > 251 {
        return Err(Error::Capacity);
    }
    for k in 0..n {
        let s = *offsets.get(k).ok_or(Error::Invalid)?;
        let d = *outputs.get(k).ok_or(Error::Invalid)?;
        let i = decode(src.get(s..).ok_or(Error::Invalid)?)?;
        let len = if k + 1 == n {
            out - d
        } else {
            outputs
                .get(k + 1)
                .ok_or(Error::Invalid)?
                .checked_sub(d)
                .ok_or(Error::Invalid)?
        };
        write(&mut block.bytes, d, window(src, s, i.len)?)?;
        if i.relative != Relative::None {
            let mut t = target(
                src.get(s..).ok_or(Error::Invalid)?,
                pc.wrapping_add(s as u64),
                i,
            )?;
            if t >= pc && t < pc.wrapping_add(pos as u64) {
                if i.relative == Relative::Rip {
                    return Err(Error::Unsupported);
                }
                let j = offsets
                    .get(..n)
                    .ok_or(Error::Invalid)?
                    .iter()
                    .position(|x| pc.wrapping_add(*x as u64) == t)
                    .ok_or(Error::Unsupported)?;
                t = dst.wrapping_add(*outputs.get(j).ok_or(Error::Invalid)? as u64);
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
    }
    Ok(block)
}
pub use crate::validator::x86 as validate;
