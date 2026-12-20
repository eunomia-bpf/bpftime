//! OS and C ABI boundary. All storage is bounded and owned by the caller.
use core::{ffi::{c_char, c_void, CStr}, ops::Deref};
// Standalone links lack runtime's strong personality definition. The weak
// symbol lets that strong definition win in combined links.
#[cfg(all(not(test), target_vendor = "apple"))]
core::arch::global_asm!(
    ".text",
    ".globl _rust_eh_personality",
    ".weak_definition _rust_eh_personality",
    "_rust_eh_personality:",
    "ret",
);
#[cfg(all(not(test), not(target_vendor = "apple")))]
core::arch::global_asm!(
    ".text",
    ".weak rust_eh_personality",
    "rust_eh_personality:",
    "ret",
);
pub type Lookup = Option<unsafe extern "C" fn(i32, i32, *const c_char, *mut c_char, usize) -> i32>;
pub fn lookup(f: Lookup, op: i32, id: i32, text: &[u8], out: &mut [u8]) -> Option<i32> {
    let f = f?; let path = if text.is_empty() { None } else { Some(PathBuf::from(text)?) };
    Some(unsafe { f(op, id, path.as_ref().map_or(core::ptr::null(), |p| p.as_ptr()), out.as_mut_ptr().cast(), out.len()) })
}
// Cold, scoped scratch mapping keeps PATH_MAX storage off arbitrary host stacks.
// Mapping failure follows the existing skipped-attachment path.
pub struct PathBuf { data: Mapping, len: usize }
impl PathBuf {
    pub fn new() -> Option<Self> { Some(Self { data: Mapping::scratch(4096)?, len: 0 }) }
    pub fn from(b: &[u8]) -> Option<Self> {
        if b.contains(&0) || b.len() >= 4096 { return None; }
        let mut p = Self::new()?; p.data.bytes_mut().get_mut(..b.len())?.copy_from_slice(b); p.len = b.len(); Some(p)
    }
    pub fn push(&mut self, b: u8) -> Option<()> {
        if self.len >= 4095 || b == 0 { return None; }
        *self.data.bytes_mut().get_mut(self.len)? = b; self.len += 1; Some(())
    }
    pub fn as_ptr(&self) -> *const c_char { self.data.ptr.cast() }
}
impl Deref for PathBuf { type Target = [u8]; fn deref(&self) -> &[u8] { self.data.bytes().get(..self.len).unwrap_or(&[]) } }
extern "C" {
    fn open(path: *const c_char, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn read(fd: i32, out: *mut c_void, n: usize) -> isize;
    fn readlink(path: *const c_char, out: *mut u8, n: usize) -> isize;
    fn getpid() -> i32;
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    fn mmap(addr: *mut c_void, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, n: usize) -> i32;
    #[cfg(target_os = "linux")] fn stat(path: *const c_char, out: *mut u64) -> i32;
}
struct File(i32);
impl File { fn open(path: &[u8]) -> Option<Self> {
    let p = PathBuf::from(path)?;
    #[cfg(target_os = "linux")] let flags = 0x80800; // O_CLOEXEC | O_NONBLOCK
    #[cfg(not(target_os = "linux"))] let flags = 0x1000004;
    let fd = unsafe { open(p.as_ptr(), flags) }; if fd >= 0 { Some(Self(fd)) } else { None }
} }
impl Drop for File { fn drop(&mut self) { unsafe { close(self.0); } } }
pub fn pid() -> u32 { unsafe { getpid() as u32 } }
pub fn executable() -> Option<PathBuf> {
    let mut p = PathBuf::new()?;
    #[cfg(target_os = "linux")]
    let n = unsafe { readlink(c"/proc/self/exe".as_ptr(), p.data.bytes_mut().as_mut_ptr(), 4096) };
    #[cfg(not(target_os = "linux"))]
    let n = { extern "C" { fn _NSGetExecutablePath(out: *mut c_char, size: *mut u32) -> i32; }
        let mut size = 4096;
        if unsafe { _NSGetExecutablePath(p.data.bytes_mut().as_mut_ptr().cast(), &mut size) } != 0 { return None; }
        p.data.bytes().iter().position(|b| *b == 0)? as isize };
    if n <= 0 || n >= 4096 { return None; } p.len = n as usize; Some(p)
}
pub fn identity(path: &[u8]) -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")] {
        let p = PathBuf::from(path)?;
        // Linux x86_64, aarch64 and riscv64 stat start with dev/ino; the
        // aligned buffer exceeds each platform's complete stat structure.
        let mut st = [0u64; 32];
        if unsafe { stat(p.as_ptr(), st.as_mut_ptr()) } != 0 { return None; }
        Some((st[0], st[1]))
    }
    #[cfg(not(target_os = "linux"))] { let _ = path; None }
}
pub struct Reader { file: File, buf: [u8; 512], pos: usize, end: usize }
impl Reader {
    pub fn open(path: &[u8]) -> Option<Self> { Some(Self { file: File::open(path)?, buf: [0;512], pos: 0, end: 0 }) }
    pub fn line<'a>(&mut self, out: &'a mut [u8]) -> Option<&'a [u8]> {
        let (mut n, mut overflow) = (0, false);
        loop {
            if self.pos == self.end {
                let got = unsafe { read(self.file.0, self.buf.as_mut_ptr().cast(), self.buf.len()) };
                if got <= 0 { return if got == 0 && n > 0 && !overflow { out.get(..n) } else { None }; }
                self.pos = 0; self.end = got as usize;
            }
            let b = *self.buf.get(self.pos)?; self.pos += 1;
            if b == b'\n' { if !overflow { return out.get(..n); } n = 0; overflow = false; continue; }
            if let Some(slot) = out.get_mut(n) { *slot = b; n += 1; } else { overflow = true; }
        }
    }
}
pub struct Mapping { ptr: *mut c_void, len: usize }
impl Mapping {
    pub fn scratch(len: usize) -> Option<Self> {
        #[cfg(target_os = "linux")] let flags = 0x22;
        #[cfg(not(target_os = "linux"))] let flags = 0x1002;
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, 3, flags, -1, 0) };
        if ptr as isize == -1 { None } else { Some(Self { ptr, len }) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] { unsafe { core::slice::from_raw_parts_mut(self.ptr.cast(), self.len) } }

    pub fn open(path: &[u8]) -> Option<Self> {
        let f = File::open(path)?;
        let len = unsafe { lseek(f.0, 0, 2) };
        if len <= 0 || len as u64 > isize::MAX as u64 { return None; }
        let ptr = unsafe { mmap(core::ptr::null_mut(), len as usize, 1, 2, f.0, 0) };
        if ptr as isize == -1 { return None; } Some(Self { ptr, len: len as usize })
    }
    pub fn bytes(&self) -> &[u8] { unsafe { core::slice::from_raw_parts(self.ptr.cast(), self.len) } }
}
impl Drop for Mapping { fn drop(&mut self) { unsafe { munmap(self.ptr, self.len); } } }
#[cfg(target_os = "linux")] #[repr(C)]
struct Phdr { typ: u32, flags: u32, offset: u64, vaddr: u64, paddr: u64, filesz: u64, memsz: u64, align: u64 }
#[cfg(target_os = "linux")] #[repr(C)]
struct Module { bias: usize, name: *const c_char, phdr: *const Phdr, phnum: u16 }
#[cfg(target_os = "linux")] extern "C" {
    fn dl_iterate_phdr(cb: unsafe extern "C" fn(*mut Module, usize, *mut c_void) -> i32, data: *mut c_void) -> i32;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}
pub fn modules<F: FnMut(&[u8], usize, usize, bool) -> bool>(mut visit: F) {
    #[cfg(target_os = "linux")] {
        struct Query<'a, F> { visit: &'a mut F, first: bool }
        unsafe extern "C" fn cb<F: FnMut(&[u8], usize, usize, bool) -> bool>(info: *mut Module, _: usize, data: *mut c_void) -> i32 {
            let q = &mut *data.cast::<Query<'_, F>>(); let m = &*info;
            let mut base = None;
            for i in 0..m.phnum as usize {
                let ph = &*m.phdr.add(i);
                if ph.typ == 1 { if let Some(start) = (m.bias as u64).checked_add(ph.vaddr).and_then(|s| s.checked_sub(ph.offset)) { base = Some(base.map_or(start, |b: u64| b.min(start))); } }
            }
            let exe = executable(); let name = cbytes(m.name);
            let path = if name.is_empty() { exe.as_deref().unwrap_or(&[]) } else { name };
            let done = (q.visit)(path, m.bias, base.unwrap_or(m.bias as u64) as usize, q.first); q.first = false; done as i32
        }
        let mut q = Query { visit: &mut visit, first: true };
        unsafe { dl_iterate_phdr(cb::<F>, &mut q as *mut Query<'_, F> as *mut c_void); }
    }
    #[cfg(not(target_os = "linux"))] { let _ = &mut visit; }
}
pub fn export(module: &[u8], symbol: &[u8]) -> *mut c_void {
    #[cfg(target_os = "linux")] {
        let Some(symbol) = PathBuf::from(symbol) else { return core::ptr::null_mut() };
        if module.is_empty() { return unsafe { dlsym(core::ptr::null_mut(), symbol.as_ptr()) }; }
        let Some(module) = PathBuf::from(module) else { return core::ptr::null_mut() };
        unsafe { let h = dlopen(module.as_ptr(), 6); if h.is_null() { return h; } let p = dlsym(h, symbol.as_ptr()); dlclose(h); p }
    }
    #[cfg(not(target_os = "linux"))] { let _ = (module, symbol); core::ptr::null_mut() }
}
fn bytes<'a>(p: *const u8, n: usize) -> &'a [u8] { if p.is_null() || n > isize::MAX as usize { &[] } else { unsafe { core::slice::from_raw_parts(p, n) } } }
fn cbytes<'a>(p: *const c_char) -> &'a [u8] { if p.is_null() { &[] } else { unsafe { CStr::from_ptr(p) }.to_bytes() } }
fn output(p: Option<PathBuf>, out: *mut c_char, cap: usize) -> i32 {
    let Some(p) = p else { return -2 }; if out.is_null() || p.len >= cap { return -28; }
    unsafe { core::ptr::copy_nonoverlapping(p.as_ptr(), out, p.len + 1); } p.len as i32
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_executable_path(out: *mut c_char, cap: usize) -> i32 { output(executable(), out, cap) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_unescape_proc_path(s: *const c_char, out: *mut c_char, cap: usize) -> i32 { output(crate::proc_maps::unescape(cbytes(s)), out, cap) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_mapped_module_path(p: *const u8, n: usize, out: *mut c_char, cap: usize) -> i32 { output(crate::proc_maps::resolve_map_file(bytes(p, n)), out, cap) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_exec_vma_by_file_offset(s: *const c_char, offset: u64) -> *mut c_void { crate::proc_maps::exec_vma(cbytes(s), offset).map_or(core::ptr::null_mut(), |a| a as *mut c_void) }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_get_module_base_addr(s: *const c_char) -> *mut c_void { crate::uprobe_elf::base_addr(cbytes(s)) }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_function_addr_by_module_offset(p: *const u8, n: usize, offset: u64) -> *mut c_void { crate::uprobe_elf::offset_addr(bytes(p, n), offset) }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_find_function_addr_by_name(s: *const c_char) -> *mut c_void { if s.is_null() { core::ptr::null_mut() } else { crate::uprobe_elf::function_by_name(cbytes(s)) } }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_find_module_export_by_name(m: *const c_char, s: *const c_char) -> *mut c_void { if s.is_null() { core::ptr::null_mut() } else { export(cbytes(m), cbytes(s)) } }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_module_mapped_extent(p: *const u8, n: usize) -> u64 { crate::proc_maps::extent(bytes(p, n)) }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_module_contains_address(p: *const u8, n: usize, a: u64) -> i32 { crate::proc_maps::contains(bytes(p, n), a) as i32 }
#[cfg(target_os = "linux")]
#[no_mangle] pub extern "C" fn bpftime_attach_rs_is_module_mapped(s: *const c_char) -> i32 { (cbytes(s).is_empty() || !crate::uprobe_elf::base_addr(cbytes(s)).is_null()) as i32 }
#[repr(C)]
pub struct SyscallSpec { pub sys_nr: i32, pub is_enter: i32, pub event: i32, pub kprobe_abi: i32 }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_synthetic_id_for_event(p: *const u8, n: usize, lookup: Lookup) -> i32 { crate::syscall_parse::synthetic_id(core::str::from_utf8(bytes(p, n)).unwrap_or(""), lookup) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_parse_syscall(p: *const u8, n: usize, lookup: Lookup, out: *mut SyscallSpec) -> i32 {
    if out.is_null() { return -22; } let mut v = [0; 4];
    let rc = crate::syscall_parse::parse(bytes(p, n), lookup, &mut v);
    unsafe { *out = SyscallSpec { sys_nr: v[0], is_enter: v[1], event: v[2], kprobe_abi: v[3] }; } rc
}

#[cfg(test)]
#[no_mangle]
pub(crate) extern "C" fn bpftime_attach_module_lookup_fixture() {}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_path_output_preserves_bytes_and_fails_open() {
        let mut out = [0i8; 64];
        let path = b"ordinary-path\0";
        assert_eq!(bpftime_attach_rs_unescape_proc_path(path.as_ptr().cast(), out.as_mut_ptr(), out.len()), 13);
        assert_eq!(bpftime_attach_rs_unescape_proc_path(path.as_ptr().cast(), out.as_mut_ptr(), 4), -28);
        assert!(PathBuf::from(&[b'x'; 4096]).is_none());
        assert_eq!(&*crate::proc_maps::unescape(b"x\\040\xff").unwrap(), b"x \xff");
        assert_eq!(&*crate::proc_maps::unescape(b"\\089").unwrap(), b"\\089");
    }
}
