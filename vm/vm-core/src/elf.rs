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
fn entries<'a, const N: usize>(file: &'a [u8], section: &[u8]) -> Option<&'a [[u8; N]]> {
    let (items, tail) = contents(file, section)?.as_chunks();
    (tail.is_empty() && wide(section, 56)? == N).then_some(items)
}
fn name<'a>(strings: &'a [u8], item: &[u8]) -> Option<&'a [u8]> {
    let s = strings.get(word(item, 0)?..)?;
    s.get(..s.iter().position(|b| *b == 0)?)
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
        let machine = if cfg!(target_arch = "x86_64") {
            62
        } else if cfg!(target_arch = "aarch64") {
            183
        } else if cfg!(target_arch = "riscv64") {
            243
        } else {
            return None;
        };
        if !file.starts_with(b"\x7fELF\x02\x01\x01")
            || half(file, 16)? != 1
            || half(file, 18)? != machine
            || word(file, 20)? != 1
            || half(file, 52)? != 64
            || half(file, 56)? != 0
            || half(file, 58)? != 64
        {
            return None;
        }
        let shoff = wide(file, 40)?;
        let (sections, tail) = file.get(shoff..)?.as_chunks::<64>();
        if shoff < 64 || !tail.is_empty() || sections.len() != half(file, 60)? {
            return None;
        }
        let strtab = |i| {
            let s: &[u8; 64] = sections.get(i)?;
            (word(s, 4)? == 3).then_some(contents(file, s)?)
        };
        let names = strtab(half(file, 62)?)?;
        let data = file.get(..shoff)?;
        let mut code = None;
        let mut sym = None;
        let mut rela = None;
        for (i, s) in sections.iter().enumerate() {
            let kind = word(s, 4)?;
            let flags = wide(s, 8)?;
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
            } else if kind != 8 {
                contents(data, s)?;
            }
            if kind == 4 {
                let target = sections.get(word(s, 44)?)?;
                let target_name = name(names, target)?;
                if section_name.strip_prefix(b".rela")? != target_name {
                    return None;
                }
                // Unwind metadata is never mapped into the executable image.
                if target_name != b".eh_frame" && rela.replace(s).is_some() {
                    return None;
                }
            } else if matches!(kind, 9 | 19)
                || matches!(section_name, b".rela.text" | b".rela.ltext")
            {
                return None;
            }
            if kind == 2 && sym.replace(i).is_some() {
                return None;
            }
        }
        let (code, text) = code?;
        let sym = sym?;
        let s = sections.get(sym)?;
        let symbols = entries::<24>(file, s)?;
        let strings = strtab(word(s, 40)?)?;
        let mut entry = None;
        for symbol in symbols {
            if name(strings, symbol)? == b"bpf_main" {
                let offset = wide(symbol, 8)?;
                let size = wide(symbol, 16)?;
                if symbol[4] != 0x12
                    || half(symbol, 6)? != code
                    || size == 0
                    || (machine == 183 && (offset | size) & 3 != 0)
                    || offset.checked_add(size)? > text.len()
                    || (machine == 243 && (offset | size) & 1 != 0)
                    || entry.replace(offset).is_some()
                {
                    return None;
                }
            }
        }
        let relocs = if let Some(s) = rela {
            if word(s, 44)? != code || word(s, 40)? != sym || wide(s, 32)? == 0 {
                return None;
            }
            entries(file, s)?
        } else {
            &[]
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
            let arm = cfg!(target_arch = "aarch64") && matches!(kind, 282 | 283);
            let riscv = cfg!(target_arch = "riscv64") && matches!(kind, 18 | 19);
            let absolute = (cfg!(target_arch = "x86_64") && kind == 1)
                || (cfg!(target_arch = "aarch64") && kind == 257);
            let sym = self.symbols.get(word(r, 12)?)?;
            if !(arm || riscv || absolute)
                || wide(r, 16)? != 0
                || half(sym, 6)? != 0
                || offset < end
            {
                return None;
            }
            end = offset.checked_add(if arm { 4 } else { 8 })?;
            if end > self.text.len() {
                return None;
            }
            if riscv {
                // CALL/CALL_PLT use AUIPC+JALR, with a separate tail-call form.
                if offset & 1 != 0
                    || !matches!(
                        wide(self.text, offset)? as u64,
                        0x0000_80e7_0000_0097 | 0x0003_0067_0000_0317
                    )
                {
                    return None;
                }
            } else if arm {
                let op = word(self.text, offset)?;
                if offset & 3 != 0 || op != if kind == 283 { 0x94000000 } else { 0x14000000 } {
                    return None;
                }
            } else if wide(self.text, offset)? != 0 {
                return None;
            }
            let symbol = name(self.strings, sym)?;
            let id = if symbol == b"__lddw_helper_map_val" {
                None
            } else {
                let digits = symbol.strip_prefix(b"_bpf_helper_ext_")?;
                if digits.len() != 4 || !digits.iter().all(u8::is_ascii_digit) {
                    return None;
                }
                Some(digits.iter().fold(0u32, |n, b| n * 10 + (b - b'0') as u32))
            };
            apply(offset, id, arm || riscv)?;
        }
        Some(self.entry)
    }
}
