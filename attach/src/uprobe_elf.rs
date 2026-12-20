use std::ffi::{c_char, c_void, CStr, CString, OsStr};
use std::{fs, os::unix::ffi::OsStrExt, path::Path};
use crate::proc_maps::{path_matches, target_path};
#[cfg(target_os = "linux")] #[repr(C)]
struct Phdr { p_type: u32, p_flags: u32, p_offset: u64, p_vaddr: u64, p_paddr: u64, p_filesz: u64, p_memsz: u64, p_align: u64 }
#[cfg(target_os = "linux")] #[repr(C)]
struct ModuleInfo { bias: usize, name: *const c_char, phdr: *const Phdr, phnum: u16 }
#[cfg(target_os = "linux")] extern "C" {
    fn dl_iterate_phdr(cb: unsafe extern "C" fn(*mut ModuleInfo, usize, *mut c_void) -> i32, data: *mut c_void) -> i32;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}
#[cfg(target_os = "linux")] fn cbytes(p: *const c_char) -> Vec<u8> {
    if p.is_null() { Vec::new() } else { unsafe { CStr::from_ptr(p) }.to_bytes().to_vec() }
}
#[cfg(target_os = "linux")] fn module_path(info: &ModuleInfo) -> Vec<u8> {
    let path = cbytes(info.name);
    if path.is_empty() { target_path(b"") } else { path }
}
#[cfg(target_os = "linux")] fn module_base(info: &ModuleInfo) -> usize {
    let (mut base, mut found) = (info.bias, false);
    if !info.phdr.is_null() {
        for i in 0..info.phnum as usize {
            let ph = unsafe { &*info.phdr.add(i) };
            if ph.p_type != 1 { continue; }
            let start = (info.bias as u64 + ph.p_vaddr - ph.p_offset) as usize;
            if !found || start < base { base = start; found = true; }
        }
    }
    base
}
#[cfg(target_os = "linux")] struct BaseQuery<'a> { wanted: &'a [u8], first: bool, base: *mut c_void }
#[cfg(target_os = "linux")] unsafe extern "C" fn base_cb(info: *mut ModuleInfo, _: usize, data: *mut c_void) -> i32 {
    let q = &mut *(data as *mut BaseQuery<'_>);
    let path = module_path(&*info);
    if (q.first && q.wanted.is_empty()) || (!q.wanted.is_empty() && path_matches(&path, q.wanted)) {
        q.base = module_base(&*info) as *mut c_void;
        return 1;
    }
    q.first = false;
    0
}
#[cfg(target_os = "linux")] pub fn base_addr(name: &[u8]) -> *mut c_void {
    let mut q = BaseQuery { wanted: name, first: true, base: std::ptr::null_mut() };
    unsafe { dl_iterate_phdr(base_cb, &mut q as *mut _ as *mut c_void); }
    q.base
}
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
    let bytes = fs::read(Path::new(OsStr::from_bytes(path))).ok()?;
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
            if value != 0 && sym_name(strtab, nameoff) == Some(name) { return Some((bias as u64 + value) as *mut c_void); }
        }
    }
    None
}
#[cfg(target_os = "linux")] struct FindQuery<'a> { name: &'a [u8], result: *mut c_void }
#[cfg(target_os = "linux")] unsafe extern "C" fn find_cb(info: *mut ModuleInfo, _: usize, data: *mut c_void) -> i32 {
    let q = &mut *(data as *mut FindQuery<'_>);
    let path = module_path(&*info);
    if !path.is_empty() { if let Some(p) = elf_symbol(&path, q.name, (*info).bias) { q.result = p; return 1; } }
    0
}
#[cfg(target_os = "linux")] pub fn function_by_name(name: &[u8]) -> *mut c_void {
    if let Ok(cname) = CString::new(name) {
        let p = unsafe { dlsym(std::ptr::null_mut(), cname.as_ptr()) };
        if !p.is_null() { return p; }
    }
    let mut q = FindQuery { name, result: std::ptr::null_mut() };
    unsafe { dl_iterate_phdr(find_cb, &mut q as *mut _ as *mut c_void); }
    q.result
}
#[cfg(target_os = "linux")] pub fn export(module: &[u8], symbol: &[u8]) -> *mut c_void {
    let Ok(symbol) = CString::new(symbol) else { return std::ptr::null_mut() };
    if module.is_empty() { return unsafe { dlsym(std::ptr::null_mut(), symbol.as_ptr()) }; }
    let Ok(module) = CString::new(module) else { return std::ptr::null_mut() };
    unsafe {
        let handle = dlopen(module.as_ptr(), 6); // RTLD_LAZY | RTLD_NOLOAD
        if handle.is_null() { return std::ptr::null_mut(); }
        let result = dlsym(handle, symbol.as_ptr());
        dlclose(handle);
        result
    }
}
#[cfg(not(target_os = "linux"))] pub fn base_addr(_: &[u8]) -> *mut c_void { std::ptr::null_mut() }
#[cfg(not(target_os = "linux"))] pub fn function_by_name(_: &[u8]) -> *mut c_void { std::ptr::null_mut() }
#[cfg(not(target_os = "linux"))] pub fn export(_: &[u8], _: &[u8]) -> *mut c_void { std::ptr::null_mut() }
pub fn offset_addr(name: &[u8], offset: u64) -> *mut c_void {
    let target = target_path(name);
    if let Some(addr) = crate::proc_maps::exec_vma(&target, offset) { return addr as *mut c_void; }
    let resolved = if name.is_empty() || path_matches(&target, &target_path(b"")) { b"".as_slice() } else { name };
    let base = base_addr(resolved) as u64;
    if base == 0 || offset > u64::MAX - base { return std::ptr::null_mut(); }
    let address = base + offset;
    if crate::proc_maps::contains(resolved, address) { address as *mut c_void } else { std::ptr::null_mut() }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[no_mangle]
    extern "C" fn bpftime_attach_module_lookup_fixture() {}

    #[test]
    fn resolves_loaded_module_base_and_internal_symbol() {
        let executable = target_path(b"");
        let mapping = crate::proc_maps::maps().into_iter().find(|m|
            m.read && m.offset == 0 && path_matches(&m.path, &executable)).unwrap();
        assert_eq!(base_addr(b"") as u64, mapping.lo);
        assert_eq!(base_addr(&executable) as u64, mapping.lo);
        assert_eq!(function_by_name(b"bpftime_attach_module_lookup_fixture"),
            bpftime_attach_module_lookup_fixture as *mut c_void);
    }
}
