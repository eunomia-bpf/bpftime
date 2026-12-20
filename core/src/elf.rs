//! ELF64 little-endian loaded-image parsing; all reads stay in supplied segments.
use crate::{window, Error, Result};
#[derive(Clone, Copy)]
pub struct Segment<'a> {
    pub address: u64,
    pub bytes: &'a [u8],
}
pub struct Image<'a> {
    pub base: u64,
    pub machine: u16,
    pub segments: &'a [Segment<'a>],
}
fn u64at(b: &[u8], p: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        window(b, p, 8)?.try_into().map_err(|_| Error::Invalid)?,
    ))
}
fn u32at(b: &[u8], p: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        window(b, p, 4)?.try_into().map_err(|_| Error::Invalid)?,
    ))
}
fn segment(bytes: &[u8], base: u64, address: u64, len: usize) -> Result<&[u8]> {
    let offset = address.checked_sub(base).ok_or(Error::Invalid)?;
    window(
        bytes,
        usize::try_from(offset).map_err(|_| Error::Range)?,
        len,
    )
}
mod loaded {
    use super::*;
    impl Image<'_> {
        pub fn read(&self, address: u64, len: usize) -> Result<&[u8]> {
            for s in self.segments {
                if let Ok(bytes) = segment(s.bytes, s.address, address, len) {
                    return Ok(bytes);
                }
            }
            Err(Error::Invalid)
        }
        fn pointer(&self, p: u64) -> Result<u64> {
            if self.read(p, 1).is_ok() {
                Ok(p)
            } else {
                self.base.checked_add(p).ok_or(Error::Range)
            }
        }
        /// Returns the first matching JUMP_SLOT/GLOB_DAT slot. Bind eagerly before use.
        /// Dynamic entries come from a bounded PT_DYNAMIC segment, ending in DT_NULL.
        pub fn find(&self, dynamic: &[u8], name: &[u8]) -> Result<u64> {
            let (mut sym, mut strtab, mut strsz) = (0, 0, 0usize);
            let (mut rela, mut relasz, mut jmp, mut jmpsz) = (0, 0usize, 0, 0usize);
            let (mut hash, mut gnu) = (0, 0);
            let (mut terminated, mut pltrel) = (false, 7);
            for d in dynamic.as_chunks::<16>().0.iter().take(4096) {
                let v = u64at(d, 8)?;
                match u64at(d, 0)? {
                    0 => {
                        terminated = true;
                        break;
                    }
                    2 => jmpsz = usize::try_from(v).map_err(|_| Error::Range)?,
                    4 => hash = self.pointer(v)?,
                    5 => strtab = self.pointer(v)?,
                    6 => sym = self.pointer(v)?,
                    7 => rela = self.pointer(v)?,
                    8 => relasz = usize::try_from(v).map_err(|_| Error::Range)?,
                    9 if v != 24 => return Err(Error::Unsupported),
                    10 => strsz = usize::try_from(v).map_err(|_| Error::Range)?,
                    11 if v != 24 => return Err(Error::Unsupported),
                    20 => pltrel = v,
                    23 => jmp = self.pointer(v)?,
                    0x6ffffef5 => gnu = self.pointer(v)?,
                    _ => {}
                }
            }
            if !terminated || sym == 0 || strtab == 0 || strsz == 0 || pltrel != 7 {
                return Err(Error::Invalid);
            }
            // SysV hash provides a precise symbol count. GNU hash gives a lower
            // bound; referenced symbols are still checked against loaded segments.
            let limit = if hash != 0 {
                u32at(self.read(hash, 8)?, 4)? as u64
            } else {
                u64::MAX
            };
            if gnu != 0 {
                let h = self.read(gnu, 16)?;
                if u32at(h, 0)? == 0 || u32at(h, 8)? == 0 {
                    return Err(Error::Invalid);
                }
            }
            let strings = self.read(strtab, strsz)?;
            for (address, size) in [(jmp, jmpsz), (rela, relasz)] {
                if size == 0 {
                    continue;
                }
                if size % 24 != 0 || size > 24 * 1048576 {
                    return Err(Error::Capacity);
                }
                for r in self.read(address, size)?.as_chunks::<24>().0 {
                    let info = u64at(r, 8)?;
                    let kind = info as u32;
                    if !matches!((self.machine, kind), (62, 6 | 7) | (183, 1025 | 1026)) {
                        continue;
                    }
                    let index = info >> 32;
                    if index >= limit {
                        return Err(Error::Invalid);
                    }
                    let at = sym
                        .checked_add(index.checked_mul(24).ok_or(Error::Range)?)
                        .ok_or(Error::Range)?;
                    let s = self.read(at, 24)?;
                    let offset = u32at(s, 0)? as usize;
                    let tail = strings.get(offset..).ok_or(Error::Invalid)?;
                    let end = tail.iter().position(|b| *b == 0).ok_or(Error::Invalid)?;
                    if tail.get(..end) == Some(name) {
                        let slot = self.base.checked_add(u64at(r, 0)?).ok_or(Error::Range)?;
                        if slot & 7 != 0 {
                            return Err(Error::Invalid);
                        }
                        return Ok(slot);
                    }
                }
            }
            Err(Error::Unsupported)
        }
    }
}
/// ELF64 program-header descriptor; the loader owns the referenced memory.
pub fn headers(h: &[u8]) -> Result<(usize, u16)> {
    if h.get(..6) != Some(&[0x7f, b'E', b'L', b'F', 2, 1]) || window(h, 54, 2)? != [56, 0] {
        return Err(Error::Unsupported);
    }
    let count = u16::from_le_bytes(window(h, 56, 2)?.try_into().map_err(|_| Error::Invalid)?);
    let offset = usize::try_from(u64at(h, 32)?).map_err(|_| Error::Range)?;
    if count > 128 || offset > 1048576 {
        return Err(Error::Capacity);
    }
    Ok((offset, count))
}
