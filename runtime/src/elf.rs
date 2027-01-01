// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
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

record! { Program {
    kind: usize, flags: usize, offset: usize, vaddr: usize, filesz: usize, memsz: usize,
} }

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
        let off = word(h, 24 + 2 * width, width);
        let (stride, count) = (word(h, i, 2), word(h, i + 2, 2));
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
        self.find::<false>(false, |s| {
            visit(s);
            false
        });
    }

    // Mapped ELF64 lookups require standard strides. File scans also accept padded ELF32/64.
    fn find<const FIXED: bool>(
        &mut self,
        dyn_: bool,
        mut f: impl FnMut(Symbol) -> bool,
    ) -> Option<usize> {
        let width = if FIXED { 8 } else { self.width };
        let info = if width == 8 { 4 } else { 12 };
        let secs = self.headers.as_ref().chunks_exact(self.stride);
        let mut load = |sec: &[u8]| table(&mut self.read, sec, width);
        let is_sym = |sec: &&[u8]| word(sec, 4, 4) == 11 || (!dyn_ && word(sec, 4, 4) == 2);
        for sec in secs.clone().filter(is_sym) {
            let stride = word(sec, 16 + 5 * width, width);
            let link = secs.clone().nth(word(sec, 8 + 4 * width, 4));
            if dyn_ {
                ok(stride == 24 && word(link?, 4, 4) == 3)?;
            } else if stride < 8 + 2 * width || (FIXED && stride != 24) {
                continue;
            }
            let (Some(strs), Some(syms)) = (link.and_then(&mut load), load(sec)) else {
                return_if!(dyn_, None);
                continue;
            };
            for sym in syms.as_ref().chunks_exact(stride) {
                let defined = sym
                    .get(info + 2..info + 4)
                    .is_some_and(|shndx| shndx != [0, 0]);
                let Some(name) = strs.as_ref().get(word(sym, 0, 4)..) else {
                    return_if!(dyn_ && defined, None);
                    continue;
                };
                let (value, size) = (word(sym, width, width), word(sym, 2 * width, width));
                let sym = Symbol {
                    name,
                    value,
                    size,
                    kind: sym.get(info).copied().unwrap_or(0) & 15,
                    defined,
                };
                return_if!(f(sym), Some(value));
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
        for rel in self.relocs {
            let (off, kind) = (word(rel, 0, 8), word(rel, 8, 4));
            let sym = self.syms.0.get(word(rel, 12, 4))?;
            ok(word(rel, 16, 8) == 0 && word(sym, 6, 2) == 0 && off >= end)?;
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
                sym_name => {
                    let digits = sym_name.strip_prefix(b"_bpf_helper_ext_")?;
                    // The ABI requires exactly four decimal digits, with no leading sign.
                    ok(digits.len() == 4)?;
                    Some(crate::maps::number(digits, 10)? as u32)
                }
            };
            apply(off, id, branch)?;
        }
        Some(self.entry)
    }
}

#[cfg(target_os = "linux")]
pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    crate::sys::linux::with_ro_file(path, 64, |bytes| {
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        bias.checked_add(lookup(bytes, name.to_bytes_with_nul(), false)?)
    })?
}

/// Resolve Linux vDSO entry points from the kernel's native ELF64 image.
#[cfg(target_os = "linux")]
pub(crate) fn vdso() -> [usize; 2] {
    (|| -> Option<[usize; 2]> {
        let (base, img) = crate::sys::linux::vdso_image()?;
        let (ph_off, ph_num) = program_table(img.first_chunk()?);
        let ph_raw = img.get(ph_off..ph_off.checked_add(ph_num * 56)?)?;
        let mut phdrs = ph_raw.as_chunks::<56>().0.iter().map(program);
        let load = phdrs.clone().find(|ph| ph.kind == 1 && ph.offset == 0)?;
        let dyn_ph = phdrs.find(|ph| ph.kind == 2)?;
        let at = |va: usize| Some(va.wrapping_sub(load.vaddr)).filter(|&off| off < img.len());
        let dyn_raw = img.get(dyn_ph.offset..dyn_ph.offset.saturating_add(dyn_ph.filesz))?;
        let dyn_tab = dyn_raw.as_chunks::<16>().0;
        let tag = |key| {
            at(word(
                dyn_tab.iter().find(|row| word(*row, 0, 8) == key)?,
                8,
                8,
            ))
        };
        let (hash, strs, syms) = (tag(4)?, img.get(tag(5)?..)?, img.get(tag(6)?..)?);
        let mut out = [0; 2];
        let count = word(img.get(hash.checked_add(4)?..)?.first_chunk::<4>()?, 0, 4);
        for sym in syms.as_chunks::<24>().0.iter().take(count) {
            let idx = match name(strs, sym).map(CStr::to_bytes) {
                Some(b"__vdso_clock_gettime" | b"__kernel_clock_gettime") => 0,
                Some(b"__vdso_getcpu" | b"__kernel_getcpu") => 1,
                _ => continue,
            };
            out[idx] = at(word(sym, 8, 8)).map_or(out[idx], |off| base.wrapping_add(off));
        }
        Some(out)
    })()
    .unwrap_or([0, 0])
}
