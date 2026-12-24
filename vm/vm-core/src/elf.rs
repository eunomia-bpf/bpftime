// SPDX-License-Identifier: MIT
//! The ELF64 subset emitted for a single native program. Both ends check it:
//! the producer can decline unsupported output, the consumer rejects bad input.

use super::check;

// ELF64 stores unsigned offsets and indices in 2, 4 or 8 little-endian bytes.
// Reject values that do not fit a host index before any slice arithmetic.
fn field(bytes: &[u8], range: core::ops::Range<usize>) -> Option<usize> {
    let src = bytes.get(range)?;
    let mut value = [0; 8];
    value.get_mut(..src.len())?.copy_from_slice(src);
    usize::try_from(u64::from_le_bytes(value)).ok()
}

fn name<'a>(strings: &'a [u8], item: &[u8]) -> Option<&'a [u8]> {
    let s = strings.get(field(item, 0..4)?..)?;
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
        let alignment = match field(file, 18..20)? {
            62 if cfg!(target_arch = "x86_64") => 1,
            183 if cfg!(target_arch = "aarch64") => 4,
            243 if cfg!(target_arch = "riscv64") => 2,
            _ => return None,
        };

        check(file.starts_with(b"\x7fELF\x02\x01\x01"))?;
        check(field(file, 16..18)? == 1 && field(file, 20..24)? == 1)?;
        // ELF header size, no program headers, 64-byte section headers.
        check(field(file, 52..54)? == 64 && file.get(56..60)? == [0, 0, 64, 0])?;

        let (data, table) = file.split_at_checked(field(file, 40..48)?)?;
        check(data.len() >= 64 && table.len() == 64 * field(file, 60..62)?)?;
        let sections = table.as_chunks::<64>().0;
        check(sections.first()? == &[0; 64])?;
        let contents = |s: &[u8]| data.get(field(s, 24..32)?..)?.get(..field(s, 32..40)?);
        let strtab = |s: &[u8]| (field(s, 4..8)? == 3).then_some(contents(s)?);
        let names = strtab(sections.get(field(file, 62..64)?)?)?;

        let mut code = None;
        let mut sym = None;
        let mut rela = None;
        for (i, s) in sections.iter().enumerate() {
            let kind = field(s, 4..8)?;
            let flags = field(s, 8..16)?;
            let linked = sections.get(field(s, 40..44)?)?;
            let label = name(names, s)?;
            check(!matches!(kind, 9 | 19))?;
            check(kind == 4 || !matches!(label, b".rela.text" | b".rela.ltext"))?;

            // SHT_NOBITS has no file payload. Bounds-check every other section here.
            let bytes = if kind == 8 { &[] } else { contents(s)? };

            // Only executable PROGBITS may contribute instructions.
            if flags & 4 != 0 {
                match (kind, label, flags) {
                    (1, b".text", 6) => {}
                    (1, b".ltext", 0x1000_0006) if cfg!(target_arch = "x86_64") => {}
                    _ => return None,
                }
                if !bytes.is_empty() {
                    check(field(s, 24..32)? >= 64 && code.replace((i, bytes)).is_none())?;
                }
            } else if matches!(kind, 2 | 4) {
                let info = field(s, 44..48)?;
                let (items, tail) = bytes.as_chunks::<24>();
                check(tail.is_empty() && field(s, 56..64)? == 24)?;
                if kind == 2 {
                    check(info <= items.len() && sym.replace((items, strtab(linked)?)).is_none())?;
                } else {
                    let target = name(names, sections.get(info)?)?;
                    check(label.strip_prefix(b".rela")? == target && field(linked, 4..8)? == 2)?;
                    // Unwind metadata is never mapped into the executable image.
                    if target != b".eh_frame" {
                        check(!items.is_empty() && rela.replace((info, items)).is_none())?;
                    }
                }
            }
        }

        let (code, text) = code?;
        let (target, relocs) = rela.unwrap_or((code, &[]));
        check(target == code)?;

        let (symbols, strings) = sym?;
        let mut entry = None;
        for s in symbols {
            let section = field(s, 6..8)?;
            // Absolute symbols (SHN_ABS) have no section, e.g. STT_FILE.
            check(section == 0xfff1 || section < sections.len())?;
            if name(strings, s)? == b"bpf_main" {
                let offset = field(s, 8..16)?;
                let size = field(s, 16..24)?;
                check(s[4] == 0x12 && section == code && entry.replace(offset).is_none())?;
                check(size != 0 && (offset | size).is_multiple_of(alignment))?;
                text.get(offset..)?.get(..size)?;
            }
        }
        Some(Self {
            text,
            entry: entry?,
            symbols,
            strings,
            relocs,
        })
    }

    // Each supported branch needs one veneer. Only AArch64 mixes absolute
    // operands and branches. Sizing never needs to resolve a symbol or read text.
    pub(super) fn veneers(&self) -> usize {
        let branch = |r: &&[u8; 24]| {
            cfg!(target_arch = "riscv64")
                || (cfg!(target_arch = "aarch64") && field(*r, 8..12) != Some(257))
        };
        self.relocs.iter().filter(branch).count()
    }

    pub fn relocate(
        &self,
        mut apply: impl FnMut(usize, Option<u32>, bool) -> Option<()>,
    ) -> Option<usize> {
        let mut end = 0;
        for r in self.relocs {
            let off = field(r, 0..8)?;
            let sym = self.symbols.get(field(r, 12..16)?)?;
            check(field(r, 16..24)? == 0 && field(sym, 6..8)? == 0 && off >= end)?;
            // Reading the complete operand also bounds the relocation in .text.
            let kind = field(r, 8..12)?;
            let operand = self.text.get(off..)?;
            let (width, branch) = match kind {
                1 if cfg!(target_arch = "x86_64") && field(operand, 0..8)? == 0 => (8, false),
                257 if cfg!(target_arch = "aarch64") && field(operand, 0..8)? == 0 => (8, false),
                282 | 283 if cfg!(target_arch = "aarch64") && off & 3 == 0 => {
                    let opcode = if kind == 283 { 0x94000000 } else { 0x14000000 };
                    check(field(operand, 0..4)? == opcode)?;
                    (4, true)
                }
                // CALL/CALL_PLT use AUIPC+JALR, with a separate tail-call form.
                18 | 19 if cfg!(target_arch = "riscv64") && off & 1 == 0 => {
                    let pair = field(operand, 0..8)? as u64;
                    check(pair == 0x0000_80e7_0000_0097 || pair == 0x0003_0067_0000_0317)?;
                    (8, true)
                }
                _ => return None,
            };
            end = off + width;

            let symbol = name(self.strings, sym)?;
            let id = if symbol == b"__lddw_helper_map_val" {
                None
            } else {
                let digits = symbol.strip_prefix(b"_bpf_helper_ext_")?;
                // Unsigned decimal parsing also accepts a leading plus. The ABI requires four digits.
                check(digits.len() == 4 && digits[0].is_ascii_digit())?;
                Some(core::str::from_utf8(digits).ok()?.parse().ok()?)
            };
            apply(off, id, branch)?;
        }
        Some(self.entry)
    }
}
