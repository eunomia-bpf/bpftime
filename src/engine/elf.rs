//! ELF64 little-endian loaded-image parsing; all reads stay in supplied segments.
use super::{window, Error, Result};

#[derive(Clone, Copy)]
pub struct Segment<'a> {
    pub address: u64,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy)]
pub struct Image<'a, const N: usize> {
    pub base: u64,
    pub machine: u16,
    pub segments: [Segment<'a>; N],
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
    impl<'a, const N: usize> Image<'a, N> {
        fn part(self, i: usize, address: u64, len: usize) -> Result<&'a [u8]> {
            let s = self.segments[i];
            segment(s.bytes, s.address, address, len)
        }
        pub fn read(self, address: u64, len: usize) -> Result<&'a [u8]> {
            let mut i = 0;
            loop {
                if i >= N {
                    return Err(Error::Invalid);
                }
                if let Ok(bytes) = self.part(i, address, len) {
                    return Ok(bytes);
                }
                i += 1;
            }
        }
        fn pointer(self, p: u64) -> Result<u64> {
            if self.read(p, 1).is_ok() {
                Ok(p)
            } else {
                self.base.checked_add(p).ok_or(Error::Range)
            }
        }
        /// Return the first matching JUMP_SLOT/GLOB_DAT slot after eager binding.
        pub fn find(self, dynamic: &[u8], name: &[u8]) -> Result<u64> {
            let (mut sym, mut strtab, mut strsz) = (0, 0, 0);
            let (mut rela, mut relasz, mut jmp, mut jmpsz) = (0, 0, 0, 0);
            let (mut hash, mut gnu, mut pltrel) = (0, 0, 7);
            let mut pos = 0;
            loop {
                if pos >= 4096 * 16 {
                    return Err(Error::Invalid);
                }
                let d = window(dynamic, pos, 16)?;
                let v = u64at(d, 8)?;
                match u64at(d, 0)? {
                    0 => {
                        return self.lookup(
                            (sym, strtab, strsz, hash, gnu, pltrel),
                            (jmp, jmpsz, rela, relasz),
                            name,
                        )
                    }
                    2 => jmpsz = v as usize,
                    4 => hash = self.pointer(v)?,
                    5 => strtab = self.pointer(v)?,
                    6 => sym = self.pointer(v)?,
                    7 => rela = self.pointer(v)?,
                    8 => relasz = v as usize,
                    9 | 11 if v != 24 => return Err(Error::Unsupported),
                    10 => strsz = v as usize,
                    20 => pltrel = v,
                    23 => jmp = self.pointer(v)?,
                    0x6ffffef5 => gnu = self.pointer(v)?,
                    _ => {}
                }
                pos += 16;
            }
        }
        fn lookup(
            self,
            (sym, strtab, strsz, hash, gnu, pltrel): (u64, u64, usize, u64, u64, u64),
            (jmp, jmpsz, rela, relasz): (u64, usize, u64, usize),
            name: &[u8],
        ) -> Result<u64> {
            if sym == 0 || strtab == 0 || strsz == 0 || pltrel != 7 {
                return Err(Error::Invalid);
            }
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
            let query = (sym, limit, self.read(strtab, strsz)?, name);
            if let Some(slot) = self.search(jmp, jmpsz, query)? {
                return Ok(slot);
            }
            self.search(rela, relasz, query)?.ok_or(Error::Unsupported)
        }
        fn search(
            self,
            address: u64,
            size: usize,
            query: (u64, u64, &[u8], &[u8]),
        ) -> Result<Option<u64>> {
            if size == 0 {
                return Ok(None);
            }
            if !table_size(size) {
                return Err(Error::Capacity);
            }
            let (sym, limit, strings, name) = query;
            let table = self.read(address, size)?;
            let mut i = 0;
            loop {
                if i >= size {
                    return Ok(None);
                }
                let r = window(table, i, 24)?;
                let info = u64at(r, 8)?;
                if pointer_kind(self.machine, info as u32) {
                    let at = super::super::got::symbol(sym, info >> 32, limit)?;
                    let s = self.read(at, 24)?;
                    let offset = u32at(s, 0)? as usize;
                    if super::super::got::matches(strings, offset, name)? {
                        return Ok(Some(super::super::got::slot(self.base, u64at(r, 0)?)?));
                    }
                }
                i += 24;
            }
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
    if count > 32 || count == 0 || offset & 7 != 0 || offset > 1048576 {
        return Err(Error::Capacity);
    }
    Ok((offset, count))
}

/// Native ELF64 program headers. Only the loader adapter constructs the slice.
#[repr(C)]
pub struct Phdr {
    pub kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    paddr: u64,
    filesz: u64,
    pub memsz: u64,
    align: u64,
}

impl Phdr {
    pub fn address(&self, base: usize) -> Option<usize> {
        let at = base.checked_add(self.vaddr as usize)?;
        at.checked_add(self.memsz as usize)?;
        Some(at)
    }
    /// Borrow only read-only loads and the region protected after relocation.
    pub fn metadata(&self) -> bool {
        (self.kind == 1 && self.flags & 6 == 4) || self.kind == 0x6474e552
    }

    pub fn readable_slot(&self, base: usize, slot: u64) -> bool {
        if self.kind != 1 || self.flags & 4 == 0 {
            return false;
        }
        match (base as u64).checked_add(self.vaddr) {
            Some(at) => super::got::contains(at, self.memsz, slot),
            None => false,
        }
    }
}

#[allow(clippy::manual_is_multiple_of)] // Keep the remainder operation visible during extraction.
fn table_size(size: usize) -> bool {
    size % 24 == 0 && size <= 24 * 1048576
}

fn pointer_kind(machine: u16, kind: u32) -> bool {
    matches!((machine, kind), (62, 6 | 7) | (183, 1025 | 1026))
}

/// ABI prefixes of the loader records. All addresses are inert until the
/// loader adapter checks list stability and borrows a record.
#[repr(C)]
pub struct Link {
    pub base: usize,
    pub name: usize,
    pub dynamic: usize,
    pub next: usize,
    pub prev: usize,
}

#[repr(C)]
pub struct Debug {
    pub version: i32,
    pub map: usize,
    pub breakpoint: usize,
    pub state: i32,
}

pub const EMPTY_SEGMENT: Segment<'static> = Segment {
    address: 0,
    bytes: &[],
};

/// Require the entire pointer to belong to a readable load.
pub fn loaded_slot(headers: &[Phdr], base: usize, slot: u64) -> Option<usize> {
    let mut i = 0;
    while i < headers.len() && i < super::got::PHDR_LIMIT {
        if headers[i].readable_slot(base, slot) {
            return Some(slot as usize);
        }
        i += 1;
    }
    None
}
