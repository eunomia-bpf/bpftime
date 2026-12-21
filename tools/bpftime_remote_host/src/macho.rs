// SPDX-License-Identifier: MIT
//! Read ARM64 module metadata without loading any image named by a client.
use crate::wire::MAX;
use std::collections::{BTreeMap, BTreeSet};
const ARM64: u32 = 0x0100000c;
fn span(b: &[u8], off: usize, n: usize) -> Option<&[u8]> {
    b.get(off..)?.get(..n)
}
fn word(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(span(b, i, 4)?.try_into().ok()?))
}
fn long(b: &[u8], i: usize) -> Option<u64> {
    Some(u64::from_le_bytes(span(b, i, 8)?.try_into().ok()?))
}
fn string(b: &[u8], off: usize) -> Option<&str> {
    let s = std::ffi::CStr::from_bytes_until_nul(b.get(off..)?).ok()?;
    s.to_str().ok()
}
#[derive(Default)]
struct Module {
    text: u64,
    symbols: BTreeMap<String, u64>,
    notes: Vec<u8>,
}
fn dof(data: &[u8], section: u64, text: u64, out: &mut Module) -> Option<()> {
    if !data.starts_with(b"\x7fDOF") {
        return None;
    }
    let stride = word(data, 24)? as usize;
    if stride < 32 {
        return None;
    }
    let table = span(
        data,
        long(data, 32)? as usize,
        stride.checked_mul(word(data, 28)? as usize)?,
    )?;
    let entry = |index: u32| span(table, (index as usize).checked_mul(stride)?, stride);
    let body = |s: &[u8]| span(data, long(s, 16)? as usize, long(s, 24)? as usize);
    for s in table.chunks_exact(stride) {
        if word(s, 0)? != 15 {
            continue;
        } // DOF_SECT_PROVIDER
        let provider = span(body(s)?, 0, 44)?;
        let names = body(entry(word(provider, 0)?)?)?;
        let probes = entry(word(provider, 4)?)?;
        let offsets = body(entry(word(provider, 12)?)?)?;
        let name = string(names, word(provider, 16)? as usize)?;
        let size = word(probes, 12)? as usize;
        if size < 48 {
            return None;
        }
        for probe in body(probes)?.chunks_exact(size) {
            let label = string(names, word(probe, 12)? as usize)?;
            let args = (0..probe[32].min(8))
                .map(|i| format!("8@x{i}"))
                .collect::<Vec<_>>()
                .join(" ");
            let start = word(probe, 28)? as usize;
            let count = u16::from_le_bytes([probe[34], probe[35]]) as usize;
            let base = match long(probe, 0)? {
                0 => section,
                v => v,
            };
            for off in span(offsets, start.checked_mul(4)?, count * 4)?
                .as_chunks::<4>()
                .0
            {
                let site = base
                    .checked_add_signed(i32::from_le_bytes(*off) as i64)?
                    .checked_sub(text)?;
                let len = 27 + name.len() + label.len() + args.len();
                let buf = &mut out.notes;
                if buf.len() + len + 24 > MAX {
                    return None;
                }
                buf.extend(8u32.to_le_bytes());
                buf.extend((len as u32).to_le_bytes());
                buf.extend(3u32.to_le_bytes());
                buf.extend(b"stapsdt\0");
                buf.extend(site.to_le_bytes());
                buf.extend([0; 16]);
                for s in [name, label, &args] {
                    buf.extend(s.as_bytes());
                    buf.push(0)
                }
                buf.resize(buf.len().next_multiple_of(4), 0);
            }
        }
    }
    Some(())
}
fn commands(header: &[u8]) -> Option<Vec<&[u8]>> {
    if word(header, 0)? != 0xfeedfacf || word(header, 4)? != ARM64 {
        return None;
    }
    let mut bytes = span(header, 32, word(header, 20)? as usize)?;
    let mut out = Vec::new();
    for _ in 0..word(header, 16)? {
        let size = word(bytes, 4)? as usize;
        if size < 8 {
            return None;
        }
        let cmd = bytes.get(..size)?;
        match word(cmd, 0)? {
            0x19 => {
                let seg = cmd.get(..72)?;
                span(cmd, 72, (word(seg, 64)? as usize).checked_mul(80)?)?;
            }
            2 => {
                cmd.get(..24)?;
            }
            _ => (),
        }
        out.push(cmd);
        bytes = &bytes[size..];
    }
    Some(out)
}
fn segment(cmd: &[u8], name: &[u8]) -> bool {
    word(cmd, 0) == Some(0x19) && cmd[8..24].starts_with(name)
}
fn parse(header: &[u8], file: &[u8], fileoff: usize) -> Option<Module> {
    let cmds = commands(header)?;
    let text = cmds.iter().find(|c| segment(c, b"__TEXT\0"))?;
    let base = long(text, 24)?;
    let mut out = Module {
        text: long(text, 32)?,
        ..Module::default()
    };
    let mut budget = MAX;
    for cmd in cmds {
        match word(cmd, 0)? {
            0x19 if fileoff == 0 => {
                for s in span(cmd, 72, word(cmd, 64)? as usize * 80)?
                    .as_chunks::<80>()
                    .0
                {
                    if s.starts_with(b"__dof") {
                        let bytes = span(file, word(s, 48)? as usize, long(s, 40)? as usize)?;
                        dof(bytes, long(s, 32)?, base, &mut out)?;
                    }
                }
            }
            2 => {
                let get = |i, n| span(file, (word(cmd, i)? as usize).checked_sub(fileoff)?, n);
                let names = get(16, word(cmd, 20)? as usize)?;
                let symbols = get(8, (word(cmd, 12)? as usize).checked_mul(16)?)?;
                for sym in symbols.as_chunks::<16>().0 {
                    let Some(off) = long(sym, 8)?.checked_sub(base) else {
                        continue;
                    };
                    if sym[4] & 0xfe != 0x0e || off >= out.text {
                        continue;
                    }
                    let raw = string(names, word(sym, 0)? as usize)?;
                    let name = raw.strip_prefix('_').unwrap_or(raw);
                    if !name.is_empty() {
                        budget = budget.checked_sub(96 + 2 * name.len())?;
                        out.symbols.entry(name.to_owned()).or_insert(off);
                    }
                }
            }
            _ => (),
        }
    }
    Some(out)
}
pub fn disk(mut file: &[u8]) -> Option<Vec<u8>> {
    let magic = word(file, 0)?;
    if matches!(magic, 0xbebafeca | 0xcafebabe) {
        let read = |b: &[u8], i| {
            word(b, i).map(|n| {
                if magic == 0xbebafeca {
                    n.swap_bytes()
                } else {
                    n
                }
            })
        };
        let arch = span(file, 8, (read(file, 4)? as usize).checked_mul(20)?)?
            .as_chunks::<20>()
            .0
            .iter()
            .find(|a| read(*a, 0) == Some(ARM64))?;
        file = span(file, read(arch, 8)? as usize, read(arch, 12)? as usize)?;
    }
    elf(parse(file, file, 0)?)
}

fn elf(m: Module) -> Option<Vec<u8>> {
    let mut offsets: BTreeSet<_> = m.symbols.values().copied().collect();
    let end = m
        .text
        .max(offsets.last().copied().unwrap_or(0).checked_add(32)?)
        .max(16);
    offsets.insert(end);
    let mut names = vec![0];
    let mut syms = vec![0; 24];
    for (name, addr) in m.symbols {
        syms.extend((names.len() as u32).to_le_bytes());
        syms.extend([0x12, 0, 1, 0]);
        syms.extend(addr.to_le_bytes());
        syms.extend((offsets.range(addr + 1..).next()? - addr).to_le_bytes());
        names.extend(name.as_bytes());
        names.push(0);
    }
    // ARM64 CIE, then one FDE per span between function boundaries.
    let mut eh = vec![
        20, 0, 0, 0, 0, 0, 0, 0, 1, 0, 4, 0x78, 30, 0x0c, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let mut start = 4u64;
    for next in offsets {
        if next <= start {
            continue;
        }
        eh.extend(28u32.to_le_bytes());
        eh.extend((eh.len() as u32).to_le_bytes());
        eh.extend(start.to_le_bytes());
        eh.extend((next - start).to_le_bytes());
        eh.extend(if next - start > 4 {
            [0x41, 0x0c, 29, 16, 0x9d, 2, 0x9e, 1]
        } else {
            [0; 8]
        });
        start = next;
    }
    eh.extend([0; 4]);
    let note = !m.notes.is_empty();
    let phnum = 1 + usize::from(note);
    let mut buf = vec![0u8; 64 + phnum * 56];
    buf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    buf[16..24].copy_from_slice(&[3, 0, 183, 0, 1, 0, 0, 0]);
    buf[32] = 64;
    buf[52..60].copy_from_slice(&[64, 0, 56, 0, phnum as u8, 0, 64, 0]);
    let mut shstr = vec![0u8];
    let mut headers = vec![0u8; 64];
    let mut emit = |label: &str, kind: u32, flags: u64, bytes: &[u8], link: u32| {
        buf.resize(buf.len().next_multiple_of(8), 0);
        let off = buf.len() as u64;
        let len = if label == ".text" {
            end
        } else {
            bytes.len() as u64
        };
        headers.extend((shstr.len() as u32).to_le_bytes());
        shstr.extend(label.as_bytes());
        shstr.push(0);
        headers.extend(kind.to_le_bytes());
        let addr = if flags & 2 != 0 { off } else { 0 };
        let info = u64::from(link != 0);
        for n in [
            flags,
            addr,
            off,
            len,
            link as u64 | (info << 32),
            8,
            info * 24,
        ] {
            headers.extend(n.to_le_bytes())
        }
        buf.extend(bytes);
        off
    };
    let text = if end <= 1 << 20 {
        vec![0; end as usize]
    } else {
        vec![]
    };
    emit(".text", if text.is_empty() { 8 } else { 1 }, 6, &text, 0);
    let noff = if note {
        emit(".note.stapsdt", 7, 0, &m.notes, 0)
    } else {
        0
    };
    emit(".eh_frame", 1, 2, &eh, 0);
    let dynstr = 4 + u32::from(note);
    emit(".dynsym", 11, 2, &syms, dynstr);
    emit(".dynstr", 3, 2, &names, 0);
    emit(".symtab", 2, 0, &syms, dynstr + 2);
    emit(".strtab", 3, 0, &names, 0);
    let str_start = emit(".shstrtab", 3, 0, &[], 0);
    let last = headers.len() - 32;
    headers[last..last + 8].copy_from_slice(&(shstr.len() as u64).to_le_bytes());
    buf.extend(shstr);
    buf.resize(buf.len().next_multiple_of(8), 0);
    let shoff = buf.len() as u64;
    buf[40..48].copy_from_slice(&shoff.to_le_bytes());
    buf[60] = (headers.len() / 64) as u8;
    buf[62] = buf[60] - 1;
    debug_assert_eq!(long(&headers, last - 8), Some(str_start));
    buf.extend(headers);
    let len = buf.len() as u64;
    let load = [
        1 | (5u64 << 32),
        0,
        0,
        0,
        len,
        len.max(end.checked_add(176)?),
        4096,
    ];
    let notes = [
        4 | (4u64 << 32),
        noff,
        noff,
        noff,
        m.notes.len() as u64,
        m.notes.len() as u64,
        4,
    ];
    for (dst, n) in buf[64..64 + phnum * 56]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(load.into_iter().chain(notes))
    {
        *dst = n.to_le_bytes();
    }
    (buf.len() <= MAX).then_some(buf)
}

#[cfg(target_os = "macos")]
mod dyld {
    use super::*;
    use std::{
        ffi::{c_char, CStr},
        sync::OnceLock,
    };
    const SYSTEM: &str = "/usr/lib/libSystem.B.dylib";
    const PREFIX: &str = "/bpftime-dyld";
    extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(i: u32) -> *const c_char;
        fn _dyld_get_image_header(i: u32) -> *const u8;
        fn _dyld_get_image_vmaddr_slide(i: u32) -> isize;
    }
    fn real(path: &str) -> Option<&str> {
        let path = path.strip_prefix(PREFIX)?;
        ((path.starts_with("/usr/lib/") || path.starts_with("/System/Library/"))
            && !path.split('/').any(|c| c == ".."))
        .then_some(path)
    }
    // Only the loader supplies pointers. Restrict all file offsets to the
    // mapped __LINKEDIT of the already-resident system image.
    fn image(path: &str) -> Option<Module> {
        unsafe {
            for i in 0.._dyld_image_count() {
                let name = _dyld_get_image_name(i);
                let p = _dyld_get_image_header(i);
                if name.is_null()
                    || p.is_null()
                    || CStr::from_ptr(name).to_bytes() != path.as_bytes()
                {
                    continue;
                }
                let len = word(std::slice::from_raw_parts(p, 32), 20)? as usize;
                let head = std::slice::from_raw_parts(p, 32 + len);
                let link = commands(head)?
                    .into_iter()
                    .find(|cmd| segment(cmd, b"__LINKEDIT\0"))?;
                let addr = (long(link, 24)? as usize)
                    .checked_add_signed(_dyld_get_image_vmaddr_slide(i))?;
                let size = long(link, 48)?.min(long(link, 32)?) as usize;
                if addr == 0 || size > isize::MAX as usize {
                    return None;
                }
                return parse(
                    head,
                    std::slice::from_raw_parts(addr as *const u8, size),
                    long(link, 40)? as usize,
                );
            }
            None
        }
    }
    type Index = BTreeMap<String, (&'static str, u64)>;
    fn umbrella() -> &'static Index {
        static INDEX: OnceLock<Index> = OnceLock::new();
        INDEX.get_or_init(|| {
            let mut entries = Index::new();
            for path in [
                "/usr/lib/system/libsystem_malloc.dylib",
                "/usr/lib/system/libsystem_c.dylib",
                "/usr/lib/system/libsystem_kernel.dylib",
                "/usr/lib/system/libsystem_pthread.dylib",
                "/usr/lib/system/libsystem_platform.dylib",
            ] {
                if let Some(mut m) = image(path) {
                    for (api, choices) in [
                        (
                            "malloc",
                            &[
                                "xzm_xzone_malloc",
                                "malloc_type_zone_malloc",
                                "szone_malloc",
                                "nanov2_malloc",
                            ][..],
                        ),
                        ("free", &["xzm_free", "szone_free", "nanov2_free"][..]),
                    ] {
                        if let Some(&addr) = choices.iter().find_map(|key| m.symbols.get(*key)) {
                            m.symbols.insert(api.into(), addr);
                        }
                    }
                    for (name, off) in m.symbols {
                        entries.entry(name).or_insert((path, off));
                    }
                }
            }
            entries
        })
    }
    const BASE: u64 = 0x10000000;
    pub fn loaded(path: &str) -> Option<Vec<u8>> {
        let path = real(path)?;
        if path != SYSTEM {
            return elf(image(path)?);
        }
        let mut m = Module::default();
        for (i, name) in umbrella().keys().enumerate() {
            m.symbols.insert(name.clone(), BASE + i as u64 * 16);
        }
        if m.symbols.is_empty() {
            return None;
        }
        elf(m)
    }
    pub fn translate(module: &str, offset: u64) -> crate::wire::Result<(String, u64)> {
        let path = if module.starts_with(PREFIX) {
            real(module).ok_or(22)?
        } else {
            module
        };
        if path == SYSTEM && offset >= BASE && offset.is_multiple_of(16) {
            let &(target, off) = umbrella()
                .values()
                .nth(((offset - BASE) / 16) as usize)
                .ok_or(22)?;
            return Ok((target.into(), off));
        }
        Ok((path.into(), offset))
    }
}
#[cfg(target_os = "macos")]
pub use dyld::{loaded, translate};

#[cfg(test)]
mod tests {
    use super::*;
    fn put(b: &mut [u8], at: usize, n: u32) {
        b[at..at + 4].copy_from_slice(&n.to_le_bytes())
    }
    #[test]
    fn module_to_elf_and_invalid_command_extents() {
        let mut b = [0; 156];
        for (i, n) in [
            (0, 0xfeedfacf),
            (4, ARM64),
            (16, 2),
            (20, 96),
            (32, 0x19),
            (36, 72),
            (64, 1024),
            (104, 2),
            (108, 24),
            (112, 128),
            (116, 1),
            (120, 144),
            (124, 12),
            (128, 1),
            (132, 0xf),
            (136, 100),
        ] {
            put(&mut b, i, n)
        }
        b[40..46].copy_from_slice(b"__TEXT");
        b[145..153].copy_from_slice(b"_compute");
        let image = disk(&b).unwrap();
        assert!(image.starts_with(b"\x7fELF"));
        assert!(image.windows(8).any(|s| s == b"compute\0"));
        assert!(image.windows(10).any(|s| s == b".eh_frame\0"));
        for (i, n) in [
            (36, 8),
            (96, 1),
            (96, u32::MAX),
            (108, 8),
            (116, u32::MAX),
            (20, 95),
        ] {
            let mut invalid = b;
            put(&mut invalid, i, n);
            assert!(disk(&invalid).is_none());
        }
    }
    #[test]
    fn dof_sections_stay_in_their_container() {
        let mut b = [0; 96];
        b[..4].copy_from_slice(b"\x7fDOF");
        for (i, n) in [(24, 32), (28, 1), (32, 64), (64, 15), (88, 44)] {
            put(&mut b, i, n)
        }
        for at in [80, 32] {
            b[at..at + 8].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
            assert!(dof(&b, 0, 0, &mut Module::default()).is_none())
        }
    }
}
