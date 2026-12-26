macro_rules! check {
    ($ok:expr, $e:expr) => {
        if !$ok {
            return Err($e);
        }
    };
}
use super::{
    window,
    x86::{self, Block, Relative},
    Error, Result,
};

/// Re-decode both streams and independently resolve every PC-relative target.
pub fn x86(src: &[u8], pc: u64, dst: u64, b: &Block) -> Result<()> {
    check!(
        b.consumed != 0 && b.len != 0 && b.consumed <= src.len() && b.len <= b.bytes.len(),
        Error::Validation
    );
    check!(
        pc.checked_add(b.consumed as u64).is_some() && dst.checked_add(b.len as u64).is_some(),
        Error::Range
    );
    // Require the canonical expansion before independently checking its targets.
    let expected = x86::relocate(src, pc, dst, b.consumed)?;
    check!(
        expected.len == b.len
            && expected.consumed == b.consumed
            && window(&expected.bytes, 0, b.len)? == window(&b.bytes, 0, b.len)?,
        Error::Validation
    );
    stream(src, pc, dst, b)
}

fn stream(src: &[u8], pc: u64, dst: u64, b: &Block) -> Result<()> {
    let (mut s, mut d) = (0, 0);
    loop {
        let a = x86::decode(src.get(s..).ok_or(Error::Invalid)?)?;
        let z = x86::decode(b.bytes.get(d..b.len).ok_or(Error::Validation)?)?;
        check!(
            a.relative == z.relative
                && !(a.terminal && s + a.len != b.consumed)
                && !(a.width == 1 && z.width != 4),
            Error::Validation
        );
        compare(src, b, s, d, a, z)?;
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
                remap(src, b, pc, dst, old, a.relative == Relative::Rip)?
            } else {
                old
            };
            check_target(new, expected, dst + (d + z.len) as u64)?;
        }
        s += a.len;
        d += z.len;
        if s >= b.consumed {
            break;
        }
    }
    check!(s == b.consumed && d == b.len, Error::Validation);
    Ok(())
}

fn remap(src: &[u8], b: &Block, pc: u64, dst: u64, old: u64, rip: bool) -> Result<u64> {
    let (mut x, mut y) = (0, 0);
    while pc.wrapping_add(x as u64) < old {
        x += x86::decode(src.get(x..).ok_or(Error::Validation)?)?.len;
        y += x86::decode(b.bytes.get(y..b.len).ok_or(Error::Validation)?)?.len;
    }
    check!(pc.wrapping_add(x as u64) == old && !rip, Error::Validation);
    Ok(dst.wrapping_add(y as u64))
}

fn check_target(new: u64, expected: u64, next: u64) -> Result<()> {
    check!(
        new == expected && super::delta(expected, next, 32).is_ok(),
        Error::Validation
    );
    Ok(())
}

fn compare(
    src: &[u8],
    b: &Block,
    s: usize,
    d: usize,
    a: x86::Instruction,
    z: x86::Instruction,
) -> Result<()> {
    if a.width == z.width && a.len == z.len {
        let left = window(src, s, a.len)?;
        let right = window(&b.bytes, d, z.len)?;
        let end = a.displacement + a.width;
        check!(
            left.get(..a.displacement) == right.get(..a.displacement)
                && left.get(end..) == right.get(end..),
            Error::Validation
        );
    } else {
        check!(
            a.width == 1
                && z.width == 4
                && matches!(a.relative, Relative::Jump | Relative::Cond(_)),
            Error::Validation
        );
    }
    Ok(())
}
