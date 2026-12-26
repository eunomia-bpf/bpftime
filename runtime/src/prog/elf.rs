// SPDX-License-Identifier: MIT
//! The ELF64 subset emitted for a single native program. Both ends check it:
//! the producer can decline unsupported output, the consumer rejects bad input.
#![forbid(unsafe_code)]

use crate::sys::elf::{name, word, MAGIC};
fn check(valid: bool) -> Option<()> {
    valid.then_some(())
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
        // Only 64-bit hosts can represent every ELF64 offset. Check the whole
        // record before using word, including on unaligned input.
        let h = file.first_chunk::<64>()?;
        check(usize::BITS == 64 && h.starts_with(MAGIC) && h[4..7] == [2, 1, 1])?;
        let alignment = match word(h, 18, 2) {
            62 if cfg!(target_arch = "x86_64") => 1,
            183 if cfg!(target_arch = "aarch64") => 4,
            243 if cfg!(target_arch = "riscv64") => 2,
            _ => return None,
        };

        check(word(h, 16, 2) == 1 && word(h, 20, 4) == 1)?;
        // ELF header size, no program headers, 64-byte section headers.
        check(word(h, 52, 2) == 64 && h[56..60] == [0, 0, 64, 0])?;

        let (data, table) = file.split_at_checked(word(h, 40, 8))?;
        check(data.len() >= 64 && table.len() == 64 * word(h, 60, 2))?;
        let sections = table.as_chunks::<64>().0;
        check(sections.first()? == &[0; 64])?;
        let contents = |s: &[u8; 64]| data.get(word(s, 24, 8)..)?.get(..word(s, 32, 8));
        let strtab = |s: &[u8; 64]| (word(s, 4, 4) == 3).then_some(contents(s)?);
        let names = strtab(sections.get(word(h, 62, 2))?)?;

        let (mut code, mut sym, mut rela) = (None, None, None);
        for (i, s) in sections.iter().enumerate() {
            let (kind, flags, info) = (word(s, 4, 4), word(s, 8, 8), word(s, 44, 4));
            let linked = sections.get(word(s, 40, 4))?;
            let label = name(names, s)?.to_bytes();
            check(!matches!(kind, 9 | 19))?;
            check(kind == 4 || !matches!(label, b".rela.text" | b".rela.ltext"))?;

            // SHT_NOBITS has no file payload. Bounds-check every other section here.
            let bytes = if kind == 8 { &[] } else { contents(s)? };

            // Only executable PROGBITS may contribute instructions.
            if flags & 4 != 0 {
                let large =
                    cfg!(target_arch = "x86_64") && label == b".ltext" && flags == 0x1000_0006;
                check(kind == 1 && (large || (label == b".text" && flags == 6)))?;
                if !bytes.is_empty() {
                    check(word(s, 24, 8) >= 64 && code.replace((i, bytes)).is_none())?;
                }
            } else if matches!(kind, 2 | 4) {
                let (items, tail) = bytes.as_chunks::<24>();
                check(tail.is_empty() && word(s, 56, 8) == 24)?;
                if kind == 2 {
                    check(info <= items.len() && sym.replace((items, strtab(linked)?)).is_none())?;
                } else {
                    let target = name(names, sections.get(info)?)?.to_bytes();
                    check(label.strip_prefix(b".rela")? == target && word(linked, 4, 4) == 2)?;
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
            let section = word(s, 6, 2);
            // Absolute symbols (SHN_ABS) have no section, e.g. STT_FILE.
            check(section == 0xfff1 || section < sections.len())?;
            if name(strings, s)? == c"bpf_main" {
                let (offset, size) = (word(s, 8, 8), word(s, 16, 8));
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
    #[cfg(target_os = "linux")]
    pub(crate) fn veneers(&self) -> usize {
        let branch = |r: &&[u8; 24]| {
            cfg!(target_arch = "riscv64")
                || (cfg!(target_arch = "aarch64") && word(*r, 8, 4) != 257)
        };
        self.relocs.iter().filter(branch).count()
    }

    pub fn relocate(
        &self,
        mut apply: impl FnMut(usize, Option<u32>, bool) -> Option<()>,
    ) -> Option<usize> {
        let mut end = 0;
        for r in self.relocs {
            let (off, kind) = (word(r, 0, 8), word(r, 8, 4));
            let sym = self.symbols.get(word(r, 12, 4))?;
            check(word(r, 16, 8) == 0 && word(sym, 6, 2) == 0 && off >= end)?;
            // Reading the complete operand also bounds the relocation in .text.
            let operand = self.text.get(off..)?;
            let (width, branch) = match kind {
                1 if cfg!(target_arch = "x86_64") && operand.starts_with(&[0; 8]) => (8, false),
                257 if cfg!(target_arch = "aarch64") && operand.starts_with(&[0; 8]) => (8, false),
                282 | 283 if cfg!(target_arch = "aarch64") && off & 3 == 0 => {
                    let opcode = if kind == 283 { 0x94000000 } else { 0x14000000 };
                    check(u32::from_le_bytes(*operand.first_chunk()?) == opcode)?;
                    (4, true)
                }
                // CALL/CALL_PLT use AUIPC+JALR, with a separate tail-call form.
                18 | 19 if cfg!(target_arch = "riscv64") && off & 1 == 0 => {
                    let pair = u64::from_le_bytes(*operand.first_chunk()?);
                    check(pair == 0x0000_80e7_0000_0097 || pair == 0x0003_0067_0000_0317)?;
                    (8, true)
                }
                _ => return None,
            };
            end = off + width;

            let symbol = name(self.strings, sym)?.to_bytes();
            let id = if symbol == b"__lddw_helper_map_val" {
                None
            } else {
                let digits = symbol.strip_prefix(b"_bpf_helper_ext_")?;
                // The ABI requires exactly four decimal digits, with no leading sign.
                check(digits.len() == 4)?;
                Some(crate::sys::number(digits, 10)? as u32)
            };
            apply(off, id, branch)?;
        }
        Some(self.entry)
    }
}

#[cfg(target_os = "linux")]
const RISCV: bool = cfg!(target_arch = "riscv64");
#[cfg(target_os = "linux")]
pub(crate) const VENEER: usize = if RISCV { 24 } else { 16 };

#[cfg(target_os = "linux")]
pub(crate) fn emit(
    obj: &Object<'_>,
    mut next: usize,
    bytes: &mut [u8],
    mut lookup: impl FnMut(Option<u32>) -> Option<(usize, usize)>,
) -> Option<(usize, u64)> {
    fn at<const N: usize>(bytes: &mut [u8], offset: usize) -> Option<&mut [u8; N]> {
        bytes.get_mut(offset..)?.first_chunk_mut()
    }
    bytes[..obj.text.len()].copy_from_slice(obj.text);
    let mut mask = 0;
    let offset = obj.relocate(|off, id, branch| {
        let (slot, addr) = lookup(id)?;
        mask |= 1u64 << slot;
        let dest = if branch {
            let delta = next.checked_sub(off)?;
            if RISCV {
                return_if!(delta >= 0x7fff_f800, None);
                *at(bytes, next)? = 0x0000_0013_0002_8067_0102_b283_0000_0297u128.to_le_bytes();
                let pair = at(bytes, off)?;
                let imm = ((delta as u64 + 0x800) & !0xfff) | ((delta as u64) << 52);
                *pair = (u64::from_le_bytes(*pair) | imm).to_le_bytes();
            } else {
                return_if!(delta >= 1 << 27, None);
                *at(bytes, next)? = 0xd61f0200_58000050u64.to_le_bytes();
                let insn = at(bytes, off)?;
                *insn =
                    ((u32::from_le_bytes(*insn) & 0xfc00_0000) | (delta as u32 >> 2)).to_le_bytes();
            }
            let literal = next + VENEER - 8;
            next += VENEER;
            literal
        } else {
            off
        };
        *at(bytes, dest)? = (addr as u64).to_le_bytes();
        Some(())
    })?;
    Some((offset, mask))
}
