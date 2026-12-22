// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;

// All records are checked for their minimum size before decoding fields.
// Section and symbol tables need not be aligned.
#[inline(always)]
pub(super) fn word(b: &[u8], off: usize, width: usize) -> usize {
    let b = &b[off..];
    match width {
        2 => u16::from_le_bytes(*b.first_chunk().unwrap()) as usize,
        4 => u32::from_le_bytes(*b.first_chunk().unwrap()) as usize,
        _ => u64::from_le_bytes(*b.first_chunk().unwrap()) as usize,
    }
}

pub type Phdr = [u8; 56];

pub struct Program {
    pub kind: usize,
    pub flags: usize,
    pub offset: usize,
    pub vaddr: usize,
    pub filesz: usize,
    pub memsz: usize,
}

pub fn program(p: &Phdr) -> Program {
    Program {
        kind: word(p, 0, 4),
        flags: word(p, 4, 4),
        offset: word(p, 8, 8),
        vaddr: word(p, 16, 8),
        filesz: word(p, 32, 8),
        memsz: word(p, 40, 8),
    }
}

// Entry point, program header offset and count of a Linux x86-64 executable or DSO.
pub fn executable(h: &[u8; 64]) -> Option<(usize, u64, usize)> {
    h.strip_prefix(b"\x7fELF\x02\x01")?;
    let half = |i| word(h, i, 2);
    matches!((half(16), half(18), half(54)), (2 | 3, 62, 56))
        .then(|| (word(h, 24, 8), word(h, 32, 8) as u64, half(56)))
}

pub struct Sections<B, F> {
    headers: B,
    read: F,
    width: usize,
    stride: usize,
    names: usize,
}

pub struct Symbol<'a> {
    pub name: &'a [u8],
    pub value: usize,
    pub size: usize,
    pub kind: u8,
    pub defined: bool,
}

// Accept either borrowed slices from a mapped file or positional reads. In
// particular, the latter never have to load a host executable's device images.
impl<B: AsRef<[u8]>, F: FnMut(usize, usize) -> Option<B>> Sections<B, F> {
    pub fn open(h: &[u8; 64], mut read: F) -> Option<Self> {
        h.strip_prefix(b"\x7fELF")?;
        (matches!(h[4], 1 | 2) && h[5] == 1).then_some(())?;
        let width = 4 * h[4] as usize;
        let off = word(h, 24 + 2 * width, width);
        let i = 34 + 3 * width;
        let stride = word(h, i, 2);
        let count = word(h, i + 2, 2);
        (off != 0 && count != 0 && stride >= 16 + 6 * width).then_some(())?;
        Some(Self {
            headers: read(off, stride.checked_mul(count)?)?,
            read,
            width,
            stride,
            names: word(h, i + 4, 2),
        })
    }

    fn table(&mut self, index: usize) -> Option<B> {
        let s = self.headers.as_ref().chunks_exact(self.stride).nth(index)?;
        let w = self.width;
        (self.read)(word(s, 8 + 2 * w, w), word(s, 8 + 3 * w, w))
    }

    pub fn named(&mut self, mut visit: impl FnMut(&CStr, usize, usize)) -> Option<()> {
        let names = self.table(self.names)?;
        let w = self.width;
        for s in self.headers.as_ref().chunks_exact(self.stride) {
            let tail = names.as_ref().get(word(s, 0, 4)..).unwrap_or_default();
            if let Ok(n) = CStr::from_bytes_until_nul(tail) {
                visit(n, word(s, 8 + w, w), word(s, 8 + 3 * w, w))
            }
        }
        Some(())
    }

    pub fn symbols(&mut self, mut visit: impl FnMut(Symbol)) {
        self.find::<false>(false, |s| {
            visit(s);
            false
        });
    }

    // Mapped ELF64 lookups require standard strides. File scans also accept padded ELF32/64.
    fn find<const FIXED: bool>(
        &mut self,
        dynsym: bool,
        mut f: impl FnMut(Symbol) -> bool,
    ) -> Option<usize> {
        let w = if FIXED { 8 } else { self.width };
        for i in 0..self.headers.as_ref().len() / self.stride {
            let s = &self.headers.as_ref()[i * self.stride..];
            let kind = word(s, 4, 4);
            if kind != 11 && (dynsym || kind != 2) {
                continue;
            }
            let stride = word(s, 16 + 5 * w, w);
            let link = word(s, 8 + 4 * w, 4);
            if dynsym {
                let strings = self.headers.as_ref().chunks_exact(self.stride).nth(link)?;
                (stride == 24 && word(strings, 4, 4) == 3).then_some(())?;
            }
            if stride < 8 + 2 * w || (FIXED && stride != 24) {
                continue;
            }
            let (Some(strings), Some(syms)) = (self.table(link), self.table(i)) else {
                if dynsym {
                    return None;
                }
                continue;
            };
            for sym in syms.as_ref().chunks_exact(stride) {
                let info = if w == 8 { 4 } else { 12 };
                let Some(name) = strings.as_ref().get(word(sym, 0, 4)..) else {
                    if dynsym && sym[6..8] != [0, 0] {
                        return None;
                    }
                    continue;
                };
                let value = word(sym, w, w);
                if f(Symbol {
                    name,
                    value,
                    size: word(sym, 2 * w, w),
                    kind: sym[info] & 15,
                    defined: sym[info + 2..info + 4] != [0, 0],
                }) {
                    return Some(value);
                }
            }
        }
        None
    }
}

/// Match a NUL-terminated name. Dynamic lookup also accepts data such as __environ.
pub fn lookup(file: &[u8], name: &[u8], dynamic: bool) -> Option<usize> {
    let first = *name.first()?;
    name.strip_suffix(&[0])?;
    let mut sections = Sections::open(file.first_chunk()?, |off, len| file.get(off..)?.get(..len))?;
    (sections.width == 8 && sections.stride == 64).then_some(())?;
    sections.find::<true>(dynamic, |s| {
        s.defined
            && (dynamic || (s.value != 0 && matches!(s.kind, 0 | 2)))
            && s.name.first() == Some(&first)
            && s.name.starts_with(name)
    })
}

pub fn symbol(file: &[u8], name: &[u8]) -> Option<usize> {
    lookup(file, name, false)
}
