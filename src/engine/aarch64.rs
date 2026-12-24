use super::{delta, Error, Result};

/// Number of words skipped before patching and whether LR has been signed.
pub fn landing(words: [u32; 3]) -> Result<(usize, bool)> {
    let mut pac = false;
    for (n, word) in words.into_iter().enumerate() {
        match word {
            0xd503241f | 0xd503245f | 0xd503249f | 0xd50324df => (),
            0xd503233f if !pac => pac = true,
            0xd503233f | 0xd503237f => return Err(Error::Unsupported),
            _ => return Ok((n, pac)),
        }
    }
    Err(Error::Unsupported)
}

fn signed(v: u32, bits: u32) -> i64 {
    ((v as i64) << (64 - bits)) >> (64 - bits)
}

/// (immediate mask, immediate shift, signed width, address scale).
fn class(i: u32) -> Option<(u32, u32, u32, u32)> {
    if i & 0x7c000000 == 0x14000000 {
        Some((0x03ffffff, 0, 26, 2))
    } else if i & 0xff000000 == 0x54000000
        || i & 0x7e000000 == 0x34000000
        || i & 0x3b000000 == 0x18000000
    {
        Some((0x00ffffe0, 5, 19, 2))
    } else if i & 0x7e000000 == 0x36000000 {
        Some((0x0007ffe0, 5, 14, 2))
    } else {
        None
    }
}

pub fn target(i: u32, pc: u64) -> Option<u64> {
    if i & 0x1f000000 == 0x10000000 {
        let imm = ((i >> 5) & 0x7ffff) << 2 | ((i >> 29) & 3);
        let page = i & 0x80000000 != 0;
        Some(
            (if page { pc & !4095 } else { pc })
                .wrapping_add((signed(imm, 21) << if page { 12 } else { 0 }) as u64),
        )
    } else {
        class(i).map(|(m, s, b, a)| pc.wrapping_add((signed((i & m) >> s, b) << a) as u64))
    }
}

pub fn relocate(i: u32, pc: u64, dst: u64) -> Result<u32> {
    if pc & 3 != 0 || dst & 3 != 0 {
        return Err(Error::Invalid);
    }
    let Some(t) = target(i, pc) else {
        // Exclusive accesses may depend on nearby instructions and the exclusive monitor.
        if i & 0x3f000000 == 0x08000000 || i & 0xffff0000 == 0 {
            return Err(Error::Unsupported);
        }
        return Ok(i);
    };
    if i & 0x1f000000 == 0x10000000 {
        let page = i & 0x80000000 != 0;
        let d = if page {
            delta(t >> 12, dst >> 12, 21)?
        } else {
            delta(t, dst, 21)?
        } as u32;
        Ok((i & !0x60ffffe0) | ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5))
    } else {
        let (m, s, b, a) = class(i).ok_or(Error::Unsupported)?;
        let d = delta(t, dst, b + a)?;
        if d & ((1 << a) - 1) != 0 {
            return Err(Error::Range);
        }
        Ok((i & !m) | (((d >> a) as u32) << s & m))
    }
}

pub fn validate(old: u32, new: u32, pc: u64, dst: u64) -> Result<()> {
    if (pc | dst) & 3 != 0 || old & 0x3f000000 == 0x08000000 || old & 0xffff0000 == 0 {
        return Err(Error::Validation);
    }
    let mask = if old & 0x1f000000 == 0x10000000 {
        0x60ffffe0
    } else {
        class(old).map(|x| x.0).unwrap_or(0)
    };
    if old & !mask != new & !mask || target(old, pc) != target(new, dst) {
        return Err(Error::Validation);
    }
    Ok(())
}

pub fn branch(pc: u64, dst: u64) -> Result<u32> {
    relocate(0x14000000, dst, pc)
}
