//! Fixed callback GOT stubs; no target instruction is copied or modified.
use crate::{aarch64, window, write, x86, Error, Result};
const X86: [u8; 16] = [
    0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0xff, 0xff, 0xff, 0x41, 0x53, 0x49, 0xbb,
];
const ARM: [u32; 8] = [
    0xd50324df, 0xd10083ff, 0xa90047f0, 0xf9000bfe, 0x58000090, 0x580000b1, 0xd61f0220, 0xd503201f,
];
pub fn build(machine: u16, pc: u64, site: u64, dispatch: u64, target: u64) -> Result<[u8; 80]> {
    let mut b = [0; 80];
    match machine {
        62 => {
            write(&mut b, 0, &X86)?;
            write(&mut b, 16, &site.to_le_bytes())?;
            write(&mut b, 24, &[0xff, 0x25, 0, 0, 0, 0])?;
            write(&mut b, 30, &dispatch.to_le_bytes())?;
        }
        183 => {
            for (n, w) in ARM.iter().enumerate() {
                write(&mut b, n * 4, &w.to_le_bytes())?;
            }
            write(&mut b, 32, &site.to_le_bytes())?;
            write(&mut b, 40, &dispatch.to_le_bytes())?;
            let tail = [
                0xd50324df,
                0xa94047f0,
                0x910083ff,
                aarch64::branch(pc.wrapping_add(76), target)?,
            ];
            for (n, w) in tail.iter().enumerate() {
                write(&mut b, 64 + n * 4, &w.to_le_bytes())?;
            }
        }
        _ => return Err(Error::Unsupported),
    }
    validate(machine, pc, site, dispatch, target, &b)?;
    Ok(b)
}
pub fn validate(
    machine: u16,
    pc: u64,
    site: u64,
    dispatch: u64,
    target: u64,
    b: &[u8],
) -> Result<()> {
    if machine == 62 {
        if window(b, 0, 16)? != X86
            || window(b, 16, 8)? != site.to_le_bytes()
            || window(b, 24, 6)? != [0xff, 0x25, 0, 0, 0, 0]
            || window(b, 30, 8)? != dispatch.to_le_bytes()
        {
            return Err(Error::Validation);
        }
        let mut offset = 0;
        for len in [4, 8, 2, 10, 6] {
            if x86::decode(b.get(offset..30).ok_or(Error::Validation)?)?.len != len {
                return Err(Error::Validation);
            }
            offset += len;
        }
    } else if machine == 183 {
        for (n, w) in ARM.iter().enumerate() {
            if window(b, n * 4, 4)? != w.to_le_bytes() {
                return Err(Error::Validation);
            }
        }
        if window(b, 32, 8)? != site.to_le_bytes() || window(b, 40, 8)? != dispatch.to_le_bytes() {
            return Err(Error::Validation);
        }
        for (n, w) in [0xd50324dfu32, 0xa94047f0, 0x910083ff].iter().enumerate() {
            if window(b, 64 + n * 4, 4)? != w.to_le_bytes() {
                return Err(Error::Validation);
            }
        }
        let branch = u32::from_le_bytes(window(b, 76, 4)?.try_into().map_err(|_| Error::Invalid)?);
        if branch & 0xfc000000 != 0x14000000
            || aarch64::target(branch, pc.wrapping_add(76)) != Some(target)
        {
            return Err(Error::Validation);
        }
    } else {
        return Err(Error::Unsupported);
    }
    Ok(())
}
