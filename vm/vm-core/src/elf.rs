// SPDX-License-Identifier: MIT
//! The ELF64 subset emitted for a single native program. Both ends check it:
//! the producer can decline unsupported output, the consumer rejects bad input.
#![forbid(unsafe_code)]

fn field<const N: usize>(bytes: &[u8], off: usize) -> Option<[u8; N]> {
    bytes.get(off..)?.first_chunk().copied()
}
fn half(b: &[u8], off: usize) -> Option<usize> {
    Some(u16::from_le_bytes(field(b, off)?) as usize)
}
fn word(b: &[u8], off: usize) -> Option<usize> {
    Some(u32::from_le_bytes(field(b, off)?) as usize)
}
fn wide(b: &[u8], off: usize) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(field(b, off)?)).ok()
}
fn contents<'a>(file: &'a [u8], section: &[u8]) -> Option<&'a [u8]> {
    file.get(wide(section, 24)?..)?.get(..wide(section, 32)?)
}
fn name<'a>(strings: &'a [u8], item: &[u8]) -> Option<&'a [u8]> {
    let s = strings.get(word(item, 0)?..)?;
    Some(core::ffi::CStr::from_bytes_until_nul(s).ok()?.to_bytes())
}

pub struct Object<'a> {
    pub text: &'a [u8],
    entry: usize,
    symbols: &'a [[u8; 24]],
    strings: &'a [u8],
    relocs: &'a [[u8; 24]],
}

impl<'a> Object<'a> {
    pub fn parse(file: &'a [u8]) -> Option<Self> {
        let machine = half(file, 18)?;
        let alignment = match machine {
            62 if cfg!(target_arch = "x86_64") => 1,
            183 if cfg!(target_arch = "aarch64") => 4,
            243 if cfg!(target_arch = "riscv64") => 2,
            _ => return None,
        };
        if !file.starts_with(b"\x7fELF\x02\x01\x01")
            || half(file, 16)? != 1
            || word(file, 20)? != 1
            || half(file, 52)? != 64
            || half(file, 56)? != 0
            || half(file, 58)? != 64
        {
            return None;
        }
        let shoff = wide(file, 40)?;
        let (data, table) = file.split_at_checked(shoff)?;
        let (sections, tail) = table.as_chunks::<64>();
        if shoff < 64
            || !tail.is_empty()
            || sections.len() != half(file, 60)?
            || sections.first()? != &[0; 64]
        {
            return None;
        }
        let entries = |s: &[u8; 64]| {
            let (items, tail) = contents(data, s)?.as_chunks::<24>();
            (tail.is_empty() && wide(s, 56)? == 24).then_some(items)
        };
        let strtab = |s: &[u8; 64]| (word(s, 4)? == 3).then_some(contents(data, s)?);
        let names = strtab(sections.get(half(file, 62)?)?)?;
        let (mut code, mut sym, mut rela) = (None, None, None);
        for (i, s) in sections.iter().enumerate() {
            let kind = word(s, 4)?;
            let flags = wide(s, 8)?;
            let linked = sections.get(word(s, 40)?)?;
            let section_name = name(names, s)?;
            if flags & 4 != 0 {
                match (kind, section_name, flags) {
                    (1, b".text", 6) => {}
                    (1, b".ltext", 0x1000_0006) if machine == 62 => {}
                    _ => return None,
                }
                let text = contents(data, s)?;
                if !text.is_empty() && (wide(s, 24)? < 64 || code.replace((i, text)).is_some()) {
                    return None;
                }
            } else if !matches!(kind, 2 | 4 | 8) {
                contents(data, s)?;
            }
            if kind == 4 {
                let target = word(s, 44)?;
                let target_name = name(names, sections.get(target)?)?;
                let records = entries(s)?;
                // Unwind metadata is never mapped into the executable image.
                if section_name.strip_prefix(b".rela")? != target_name
                    || word(linked, 4)? != 2
                    || (target_name != b".eh_frame"
                        && (records.is_empty() || rela.replace((target, records)).is_some()))
                {
                    return None;
                }
            } else if matches!(kind, 9 | 19)
                || matches!(section_name, b".rela.text" | b".rela.ltext")
            {
                return None;
            }
            if kind == 2 {
                let symbols = entries(s)?;
                if word(s, 44)? > symbols.len() || sym.replace((symbols, strtab(linked)?)).is_some()
                {
                    return None;
                }
            }
        }
        let (code, text) = code?;
        let (symbols, strings) = sym?;
        let mut entry = None;
        for symbol in symbols {
            let section = half(symbol, 6)?;
            // Absolute symbols (SHN_ABS) have no section, e.g. STT_FILE.
            if section != 0xfff1 && section >= sections.len() {
                return None;
            }
            if name(strings, symbol)? == b"bpf_main" {
                let offset = wide(symbol, 8)?;
                let size = wide(symbol, 16)?;
                if symbol[4] != 0x12
                    || section != code
                    || size == 0
                    || !(offset | size).is_multiple_of(alignment)
                    || offset.checked_add(size)? > text.len()
                    || entry.replace(offset).is_some()
                {
                    return None;
                }
            }
        }
        let relocs = match rela {
            Some((target, records)) if target == code => records,
            Some(_) => return None,
            None => &[],
        };
        Some(Self {
            text,
            entry: entry?,
            symbols,
            strings,
            relocs,
        })
    }

    pub fn relocate(
        &self,
        mut apply: impl FnMut(usize, Option<u32>, bool) -> Option<()>,
    ) -> Option<usize> {
        let mut end = 0;
        for r in self.relocs {
            let offset = wide(r, 0)?;
            let kind = word(r, 8)?;
            let sym = self.symbols.get(word(r, 12)?)?;
            if wide(r, 16)? != 0 || half(sym, 6)? != 0 || offset < end {
                return None;
            }
            // Reading the complete operand also bounds the relocation in .text.
            let (width, branch) = match kind {
                1 if cfg!(target_arch = "x86_64") && wide(self.text, offset)? == 0 => (8, false),
                257 if cfg!(target_arch = "aarch64") && wide(self.text, offset)? == 0 => (8, false),
                282 | 283 if cfg!(target_arch = "aarch64") => {
                    let op = if kind == 283 { 0x94000000 } else { 0x14000000 };
                    if offset & 3 != 0 || word(self.text, offset)? != op {
                        return None;
                    }
                    (4, true)
                }
                // CALL/CALL_PLT use AUIPC+JALR, with a separate tail-call form.
                18 | 19 if cfg!(target_arch = "riscv64") && offset & 1 == 0 => {
                    match wide(self.text, offset)? as u64 {
                        0x0000_80e7_0000_0097 | 0x0003_0067_0000_0317 => (8, true),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            end = offset.checked_add(width)?;
            let symbol = name(self.strings, sym)?;
            let id = if symbol == b"__lddw_helper_map_val" {
                None
            } else {
                let digits: &[u8; 4] = symbol.strip_prefix(b"_bpf_helper_ext_")?.try_into().ok()?;
                Some(digits.iter().try_fold(0u32, |n, &b| {
                    b.is_ascii_digit().then(|| n * 10 + u32::from(b - b'0'))
                })?)
            };
            apply(offset, id, branch)?;
        }
        Some(self.entry)
    }
}
