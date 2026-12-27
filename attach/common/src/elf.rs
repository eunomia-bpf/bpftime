// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{Addr, Str};
use core::ffi::CStr;

pub const MAGIC: &[u8; 4] = b"\x7fELF";

const HOST: (usize, usize) = match () {
    _ if cfg!(target_arch = "x86_64") => (62, 1),
    _ if cfg!(target_arch = "aarch64") => (183, 4),
    _ if cfg!(target_arch = "riscv64") => (243, 2),
    _ => (0, 1),
};

#[inline(always)]
fn ok(v: bool) -> Option<()> {
    v.then_some(())
}

/// Reject only confirmed mismatches before calling the real loader.
#[cfg(target_os = "linux")]
pub fn wrong_arch(h: &[u8]) -> bool {
    h.len() >= 16
        && h.starts_with(MAGIC)
        && (h[4] == 1 || h.len() >= 64 && word(h, 18, 2) != HOST.0)
}

/// Read a 2-, 4- or 8-byte little-endian field from a record whose size
/// has already been checked. Section and symbol tables need not be aligned.
#[inline(always)]
pub fn word(b: &[u8], off: usize, width: usize) -> usize {
    let (mut out, n) = ([0u8; 8], width.min(8));
    if let Some(src) = b.get(off..off.saturating_add(n)) {
        out[..n].copy_from_slice(src);
    }
    usize::from_le_bytes(out)
}

/// Section and symbol records both start with a string table offset.
pub fn name<'a>(strings: &'a [u8], record: &[u8]) -> Option<&'a CStr> {
    CStr::from_bytes_until_nul(strings.get(word(record.first_chunk::<4>()?, 0, 4)..)?).ok()
}

pub type Phdr = [u8; 56];

/// Shared prefix of Linux dl_phdr_info.
#[repr(C)]
pub struct Module {
    pub bias: usize,
    pub name: Str,
    pub headers: *const Phdr,
    pub count: u16,
}

#[repr(C)]
#[derive(Default)]
pub struct DlInfo {
    pub file: Str,
    pub base: Addr,
    pub name: Str,
    pub addr: Addr,
}
#[cfg(target_os = "linux")]
pub use crate::raw::{dl_iterate_phdr, dladdr};

pub struct Program {
    pub kind: usize,
    pub flags: usize,
    pub offset: usize,
    pub vaddr: usize,
    pub filesz: usize,
    pub memsz: usize,
}

#[inline]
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

/// Offset and count of the ELF64 program table.
#[inline]
pub fn program_table(h: &[u8; 64]) -> (usize, usize) {
    (word(h, 32, 8), word(h, 56, 2))
}

// Entry point, program header offset and count of a Linux x86-64 executable or DSO.
pub fn executable(h: &[u8; 64]) -> Option<(usize, u64, usize)> {
    ok(h.starts_with(MAGIC) && h[4..6] == [2, 1])?;
    let (off, count) = program_table(h);
    let ok_hdr = matches!(
        (word(h, 16, 2), word(h, 18, 2), word(h, 54, 2)),
        (2 | 3, 62, 56)
    );
    ok(ok_hdr)?;
    Some((word(h, 24, 8), off as u64, count))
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

fn table<B>(read: impl FnOnce(usize, usize) -> Option<B>, s: &[u8], w: usize) -> Option<B> {
    read(word(s, 8 + 2 * w, w), word(s, 8 + 3 * w, w))
}

// Accept either borrowed slices from a mapped file or positional reads. In
// particular, the latter never have to load a host executable's device images.
impl<B: AsRef<[u8]>, F: FnMut(usize, usize) -> Option<B>> Sections<B, F> {
    pub fn open(h: &[u8; 64], mut read: F) -> Option<Self> {
        ok(h.starts_with(MAGIC) && matches!(h[4], 1 | 2) && h[5] == 1)?;
        let (width, i) = (4 * h[4] as usize, 34 + 12 * h[4] as usize);
        let (off, stride, count) = (
            word(h, 24 + 2 * width, width),
            word(h, i, 2),
            word(h, i + 2, 2),
        );
        ok(off != 0 && count != 0 && stride >= 16 + 6 * width)?;
        let headers = read(off, stride.checked_mul(count)?)?;
        let names = word(h, i + 4, 2);
        Some(Self {
            headers,
            read,
            width,
            stride,
            names,
        })
    }

    pub fn named(&mut self, mut visit: impl FnMut(&CStr, usize, usize)) -> Option<()> {
        let (secs, w) = (self.headers.as_ref().chunks_exact(self.stride), self.width);
        let names = table(&mut self.read, secs.clone().nth(self.names)?, w)?;
        for s in secs {
            if let Some(n) = name(names.as_ref(), s) {
                visit(n, word(s, 8 + w, w), word(s, 8 + 3 * w, w));
            }
        }
        Some(())
    }

    pub fn symbols(&mut self, mut visit: impl FnMut(Symbol)) {
        self.find::<false>(false, |s| (visit(s), false).1);
    }

    // Mapped ELF64 lookups require standard strides. File scans also accept padded ELF32/64.
    fn find<const FIXED: bool>(
        &mut self,
        dyn_: bool,
        mut f: impl FnMut(Symbol) -> bool,
    ) -> Option<usize> {
        let w = if FIXED { 8 } else { self.width };
        let (info, secs) = (
            if w == 8 { 4 } else { 12 },
            self.headers.as_ref().chunks_exact(self.stride),
        );
        let mut load = |s: &[u8]| table(&mut self.read, s, w);
        for s in secs
            .clone()
            .filter(|s| word(s, 4, 4) == 11 || (!dyn_ && word(s, 4, 4) == 2))
        {
            let (stride, link) = (
                word(s, 16 + 5 * w, w),
                secs.clone().nth(word(s, 8 + 4 * w, 4)),
            );
            if dyn_ {
                ok(stride == 24 && word(link?, 4, 4) == 3)?;
            } else if stride < 8 + 2 * w || (FIXED && stride != 24) {
                continue;
            }
            let (Some(strs), Some(syms)) = (link.and_then(&mut load), load(s)) else {
                return_if!(dyn_, None);
                continue;
            };
            for sym in syms.as_ref().chunks_exact(stride) {
                let defined = sym[info + 2..info + 4] != [0, 0];
                let Some(name) = strs.as_ref().get(word(sym, 0, 4)..) else {
                    return_if!(dyn_ && defined, None);
                    continue;
                };
                let (value, size, kind) = (word(sym, w, w), word(sym, 2 * w, w), sym[info] & 15);
                return_if!(
                    f(Symbol {
                        name,
                        value,
                        size,
                        kind,
                        defined
                    }),
                    Some(value)
                );
            }
        }
        None
    }
}

/// Match a NUL-terminated name. Dynamic lookup also accepts data such as __environ.
pub fn lookup(file: &[u8], name: &[u8], dynamic: bool) -> Option<usize> {
    name.strip_suffix(&[0])?;
    let mut s = Sections::open(file.first_chunk()?, |off, len| file.get(off..)?.get(..len))?;
    ok(s.width == 8 && s.stride == 64)?;
    s.find::<true>(dynamic, |sym| {
        sym.defined
            && (dynamic || (sym.value != 0 && matches!(sym.kind, 0 | 2)))
            && sym.name.starts_with(name)
    })
}

/// Relocatable ELF64 subset emitted for a single native program.
/// Both producer and consumer validate it before accepting or loading output.
pub struct Object<'a> {
    pub text: &'a [u8],
    entry: usize,
    syms: (&'a [[u8; 24]], &'a [u8]),
    relocs: &'a [[u8; 24]],
}

impl<'a> Object<'a> {
    pub fn parse(file: &'a [u8]) -> Option<Self> {
        // Only 64-bit hosts can represent every ELF64 offset. Check the whole
        // record before using word, including on unaligned input.
        let (h, (mach, align)) = (file.first_chunk::<64>()?, HOST);
        ok(usize::BITS == 64 && mach != 0 && h.starts_with(MAGIC) && h[4..7] == [2, 1, 1])?;
        // ET_REL, host machine, EV_CURRENT, 64-byte header, no phdrs, 64-byte shdrs.
        ok(word(h, 16, 2) == 1 && word(h, 18, 2) == mach && word(h, 20, 4) == 1)?;
        ok(word(h, 52, 2) == 64 && h[56..60] == [0, 0, 64, 0])?;
        let (data, table) = file.split_at_checked(word(h, 40, 8))?;
        let secs = table.as_chunks::<64>().0;
        ok(data.len() >= 64 && table.len() == 64 * word(h, 60, 2) && secs.first()? == &[0; 64])?;
        let slice = |s: &[u8; 64]| data.get(word(s, 24, 8)..)?.get(..word(s, 32, 8));
        let strtab = |s: &[u8; 64]| (word(s, 4, 4) == 3).then_some(slice(s)?);
        let names = strtab(secs.get(word(h, 62, 2))?)?;

        let (mut code, mut sym, mut rela) = (None, None, None);
        for (i, s) in secs.iter().enumerate() {
            let (kind, flags, info) = (word(s, 4, 4), word(s, 8, 8), word(s, 44, 4));
            let (link, label) = (secs.get(word(s, 40, 4))?, name(names, s)?.to_bytes());
            ok(!matches!(kind, 9 | 19))?;
            ok(kind == 4 || !matches!(label, b".rela.text" | b".rela.ltext"))?;
            // SHT_NOBITS has no file payload. Bounds-check every other section here.
            let bytes = if kind == 8 { &[] } else { slice(s)? };
            if flags & 4 != 0 {
                // Only executable PROGBITS may contribute instructions.
                let ltext =
                    cfg!(target_arch = "x86_64") && label == b".ltext" && flags == 0x1000_0006;
                ok(kind == 1 && (ltext || (label == b".text" && flags == 6)))?;
                ok(bytes.is_empty() || word(s, 24, 8) >= 64 && code.replace((i, bytes)).is_none())?;
            } else if matches!(kind, 2 | 4) {
                let (items, tail) = bytes.as_chunks::<24>();
                ok(tail.is_empty() && word(s, 56, 8) == 24)?;
                if kind == 2 {
                    ok(info <= items.len() && sym.replace((items, strtab(link)?)).is_none())?;
                } else {
                    let dst = name(names, secs.get(info)?)?.to_bytes();
                    ok(label.strip_prefix(b".rela")? == dst && word(link, 4, 4) == 2)?;
                    // Unwind metadata is never mapped into the executable image.
                    ok(dst == b".eh_frame"
                        || !items.is_empty() && rela.replace((info, items)).is_none())?;
                }
            }
        }
        let ((code, text), syms) = (code?, sym?);
        let (target, relocs) = rela.unwrap_or((code, &[]));
        ok(target == code)?;
        let mut entry = None;
        for s in syms.0 {
            let sec = word(s, 6, 2);
            // Absolute symbols (SHN_ABS) have no section, e.g. STT_FILE.
            ok(sec == 0xfff1 || sec < secs.len())?;
            if name(syms.1, s)? == c"bpf_main" {
                let (off, sz) = (word(s, 8, 8), word(s, 16, 8));
                ok(s[4] == 0x12 && sec == code && sz != 0 && (off | sz).is_multiple_of(align))?;
                ok(entry.replace(off).is_none())?;
                text.get(off..)?.get(..sz)?;
            }
        }
        Some(Self {
            text,
            entry: entry?,
            syms,
            relocs,
        })
    }

    // Each supported branch needs one veneer. Only AArch64 mixes absolute operands and branches.
    pub fn veneers(&self) -> usize {
        let br = |r: &&[u8; 24]| {
            cfg!(target_arch = "riscv64") || cfg!(target_arch = "aarch64") && word(*r, 8, 4) != 257
        };
        self.relocs.iter().filter(br).count()
    }

    pub fn relocate(
        &self,
        mut apply: impl FnMut(usize, Option<u32>, bool) -> Option<()>,
    ) -> Option<usize> {
        let mut end = 0;
        for r in self.relocs {
            let (off, kind, sym) = (
                word(r, 0, 8),
                word(r, 8, 4),
                self.syms.0.get(word(r, 12, 4))?,
            );
            ok(word(r, 16, 8) == 0 && word(sym, 6, 2) == 0 && off >= end)?;
            // Reading the complete operand also bounds the relocation in .text.
            let op = self.text.get(off..)?;
            let (width, branch) = match kind {
                1 if cfg!(target_arch = "x86_64") && op.starts_with(&[0; 8]) => (8, false),
                257 if cfg!(target_arch = "aarch64") && op.starts_with(&[0; 8]) => (8, false),
                282 | 283 if cfg!(target_arch = "aarch64") && off & 3 == 0 => {
                    let ins = if kind == 283 { 0x94000000 } else { 0x14000000 };
                    ok(u32::from_le_bytes(*op.first_chunk()?) == ins)?;
                    (4, true)
                }
                // CALL/CALL_PLT use AUIPC+JALR, with a separate tail-call form.
                18 | 19 if cfg!(target_arch = "riscv64") && off & 1 == 0 => {
                    let p = u64::from_le_bytes(*op.first_chunk()?);
                    ok(p == 0x0000_80e7_0000_0097 || p == 0x0003_0067_0000_0317)?;
                    (8, true)
                }
                _ => return None,
            };
            end = off + width;
            let id = match name(self.syms.1, sym)?.to_bytes() {
                b"__lddw_helper_map_val" => None,
                s => {
                    let d = s.strip_prefix(b"_bpf_helper_ext_")?;
                    // The ABI requires exactly four decimal digits, with no leading sign.
                    Some((d.len() == 4).then(|| crate::number(d, 10)).flatten()? as u32)
                }
            };
            apply(off, id, branch)?;
        }
        Some(self.entry)
    }
}
