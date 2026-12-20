#![forbid(unsafe_code)]
use core::ffi::c_void;
use crate::proc_maps::{path_matches, target_path};
fn range(bytes: &[u8], start: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(start).ok()?;
    bytes.get(start..start.checked_add(usize::try_from(size).ok()?)?)
}
fn sym_name(strtab: &[u8], offset: u32) -> Option<&[u8]> {
    let rest = strtab.get(offset as usize..)?;
    Some(&rest[..rest.iter().position(|b| *b == 0)?])
}
// Validate every section, string offset and symbol range before dereferencing.
fn elf_symbol(path: &[u8], name: &[u8], bias: usize) -> Option<*mut c_void> {
    let file = crate::ffi::Mapping::open(path)?;
    let bytes = file.bytes();
    if bytes.get(..7)? != b"\x7fELF\x02\x01\x01" { return None; }
    let u16at = |off| bytes.get(off..off + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u64at = |off| bytes.get(off..off + 8).and_then(|b| b.try_into().ok().map(u64::from_le_bytes));
    let shoff = u64at(0x28)?;
    let shnum = u16at(0x3c)? as u64;
    if u16at(0x3a)? != 64 || shnum == 0 { return None; }
    let headers = range(&bytes, shoff, shnum.checked_mul(64)?)?;
    for h in headers.chunks_exact(64) {
        let typ = u32::from_le_bytes(h[4..8].try_into().ok()?);
        if typ != 2 && typ != 11 { continue; } // SYMTAB / DYNSYM
        let link = u32::from_le_bytes(h[40..44].try_into().ok()?) as usize;
        if u64::from_le_bytes(h[56..64].try_into().ok()?) != 24 || link >= shnum as usize { continue; }
        let strh = &headers[link * 64..link * 64 + 64];
        let (stroff, strsize) = (u64::from_le_bytes(strh[24..32].try_into().ok()?), u64::from_le_bytes(strh[32..40].try_into().ok()?));
        let Some(strtab) = range(&bytes, stroff, strsize) else { continue; };
        let (off, size) = (u64::from_le_bytes(h[24..32].try_into().ok()?), u64::from_le_bytes(h[32..40].try_into().ok()?));
        let Some(syms) = range(&bytes, off, size) else { continue; };
        for s in syms.chunks_exact(24) {
            if s[6..8] == [0, 0] || !matches!(s[4] & 15, 0 | 2) { continue; }
            let value = u64::from_le_bytes(s[8..16].try_into().ok()?);
            let nameoff = u32::from_le_bytes(s[0..4].try_into().ok()?);
            if value != 0 && sym_name(strtab, nameoff) == Some(name) { return Some(((bias as u64).checked_add(value)?) as *mut c_void); }
        }
    }
    None
}
pub fn base_addr(name: &[u8]) -> *mut c_void {
    let mut result = core::ptr::null_mut();
    crate::ffi::modules(|path, _, base, first| {
        if (first && name.is_empty()) || (!name.is_empty() && path_matches(path, name)) { result = base as *mut c_void; true } else { false }
    });
    result
}
pub fn function_by_name(name: &[u8]) -> *mut c_void {
    let p = crate::ffi::export(b"", name);
    if !p.is_null() { return p; }
    let mut result = core::ptr::null_mut();
    crate::ffi::modules(|path, bias, _, _| {
        if let Some(p) = elf_symbol(path, name, bias) { result = p; true } else { false }
    });
    result
}
pub fn offset_addr(name: &[u8], offset: u64) -> *mut c_void {
    let Some(target) = target_path(name) else { return core::ptr::null_mut() };
    if let Some(addr) = crate::proc_maps::exec_vma(&target, offset) { return addr as *mut c_void; }
    let Some(exe) = target_path(b"") else { return core::ptr::null_mut() };
    let resolved = if name.is_empty() || path_matches(&target, &exe) { b"".as_slice() } else { name };
    let base = base_addr(resolved) as u64;
    let Some(address) = base.checked_add(offset).filter(|_| base != 0) else { return core::ptr::null_mut() };
    if crate::proc_maps::contains(resolved, address) { address as *mut c_void } else { core::ptr::null_mut() }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    #[test]
    fn resolves_loaded_module_base_and_internal_symbol() {
        let executable = target_path(b"").unwrap();
        let mut mapping = None;
        crate::proc_maps::maps(|m| {
            if m.read && m.offset == 0 && path_matches(&m.path, &executable) { mapping = Some(m.lo); true } else { false }
        });
        assert_eq!(Some(base_addr(b"") as u64), mapping);
        assert_eq!(Some(base_addr(&executable) as u64), mapping);
        assert_eq!(function_by_name(b"bpftime_attach_module_lookup_fixture"), crate::ffi::bpftime_attach_module_lookup_fixture as *mut c_void);
    }
}
