// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

fn word(b: &[u8], pos: usize) -> Option<usize> {
    usize::try_from(u64::from_ne_bytes(b.get(pos..)?.first_chunk().copied()?)).ok()
}

fn section<'a>(file: &'a [u8], sh: &[u8]) -> Option<&'a [u8]> {
    file.get(word(sh, 24)?..)?.get(..word(sh, 32)?)
}

// Native ELF64. Read fields as bytes, including unaligned section tables.
pub fn symbol(file: &[u8], name: &[u8]) -> Option<usize> {
    if !file.starts_with(b"\x7fELF\x02") || file.get(58..60)? != 64u16.to_ne_bytes() {
        return None;
    }
    let count = u16::from_ne_bytes(*file.get(60..)?.first_chunk()?) as usize;
    let offset = core::num::NonZeroUsize::new(word(file, 40)?)?.get();
    let (headers, _) = file.get(offset..)?.get(..count * 64)?.as_chunks::<64>();
    for sh in headers {
        let kind = u32::from_ne_bytes(*sh.get(4..)?.first_chunk()?);
        if !matches!(kind, 2 | 11) || word(sh, 56)? != 24 {
            continue;
        }
        let link = u32::from_ne_bytes(*sh.get(40..)?.first_chunk()?) as usize;
        let Some(strings) = headers.get(link).and_then(|s| section(file, s)) else {
            continue;
        };
        for sym in section(file, sh).unwrap_or_default().as_chunks::<24>().0 {
            if !matches!(sym[4] & 15, 0 | 2) || sym[6..8] == [0, 0] {
                continue;
            }
            let pos = u32::from_ne_bytes(*sym.first_chunk()?) as usize;
            let value = word(sym, 8)?;
            if value != 0
                && strings.get(pos) == name.first()
                && strings.get(pos..)?.starts_with(name)
            {
                return Some(value);
            }
        }
    }
    None
}
