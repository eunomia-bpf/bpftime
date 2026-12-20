use crate::{
    window,
    x86::{self, Block, Relative},
    Error, Result,
};
/// Re-decode both streams and independently resolve every PC-relative target.
pub fn x86(src: &[u8], pc: u64, dst: u64, b: &Block) -> Result<()> {
    if b.consumed == 0 || b.len == 0 || b.consumed > src.len() || b.len > b.bytes.len() {
        return Err(Error::Validation);
    }
    if pc.checked_add(b.consumed as u64).is_none() || dst.checked_add(b.len as u64).is_none() {
        return Err(Error::Range);
    }
    let (mut s, mut d) = (0, 0);
    while s < b.consumed {
        let a = x86::decode(src.get(s..).ok_or(Error::Invalid)?)?;
        let z = x86::decode(b.bytes.get(d..b.len).ok_or(Error::Validation)?)?;
        if a.relative != z.relative
            || (a.terminal && s + a.len != b.consumed)
            || (a.width == 1 && z.width != 4)
        {
            return Err(Error::Validation);
        }
        if a.width == z.width && a.len == z.len {
            for k in 0..a.len {
                if a.relative != Relative::None
                    && k >= a.displacement
                    && k < a.displacement + a.width
                {
                    continue;
                }
                if src.get(s + k) != b.bytes.get(d + k) {
                    return Err(Error::Validation);
                }
            }
        } else if !matches!(
            (a.relative, a.width, z.width),
            (Relative::Jump | Relative::Cond(_), 1, 4)
        ) {
            return Err(Error::Validation);
        }
        if a.relative != Relative::None {
            let old = x86::target(
                src.get(s..).ok_or(Error::Validation)?,
                pc.wrapping_add(s as u64),
                a,
            )?;
            let new = x86::target(
                b.bytes.get(d..).ok_or(Error::Validation)?,
                dst.wrapping_add(d as u64),
                z,
            )?;
            let expected = if old >= pc && old < pc.wrapping_add(b.consumed as u64) {
                let (mut x, mut y) = (0, 0);
                while pc.wrapping_add(x as u64) < old {
                    x += x86::decode(src.get(x..).ok_or(Error::Validation)?)?.len;
                    y += x86::decode(b.bytes.get(y..b.len).ok_or(Error::Validation)?)?.len;
                }
                if pc.wrapping_add(x as u64) != old || a.relative == Relative::Rip {
                    return Err(Error::Validation);
                }
                dst.wrapping_add(y as u64)
            } else {
                old
            };
            if new != expected || crate::delta(expected, dst + (d + z.len) as u64, 32).is_err() {
                return Err(Error::Validation);
            }
        } else if window(src, s, a.len)? != window(&b.bytes, d, z.len)? {
            return Err(Error::Validation);
        }
        s += a.len;
        d += z.len;
    }
    if s != b.consumed || d != b.len {
        return Err(Error::Validation);
    }
    Ok(())
}
