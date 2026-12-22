//! Read section tables on demand. Debug sections and embedded device images
//! can dwarf the host symbol table, so never read the entire executable.
use std::ffi::{c_char, CStr, CString, OsStr};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;

#[forbid(unsafe_code)]
fn word(b: &[u8], off: usize, width: usize) -> usize {
    b[off..off + width]
        .iter()
        .rev()
        .fold(0, |n, &v| n << 8 | v as usize)
}
#[forbid(unsafe_code)]
fn name(b: &[u8], off: usize) -> Option<&CStr> {
    CStr::from_bytes_until_nul(b.get(off..)?).ok()
}

struct Symbol {
    start: usize,
    end: usize,
    name: CString,
}
type Symbols = Vec<Symbol>;

#[forbid(unsafe_code)]
fn lookup(symbols: &[Symbol], addr: usize) -> Option<&CStr> {
    let n = symbols.partition_point(|s| s.start <= addr);
    // Skip interior labels, but never extend a zero-sized symbol to the next one.
    symbols[..n]
        .iter()
        .rev()
        .find(|s| s.start == addr || s.end > s.start)
        .filter(|s| s.start == addr || addr < s.end)
        .map(|s| s.name.as_c_str())
}

struct Elf<F> {
    file: F,
    len: usize,
    width: usize,
    sections: Vec<u8>,
    stride: usize,
    names: usize,
}
#[forbid(unsafe_code)]
impl<F: Read + Seek> Elf<F> {
    fn open(mut file: F) -> Option<Self> {
        let mut h = [0; 64];
        file.read_exact(&mut h).ok()?;
        if &h[..4] != b"\x7fELF" || h[5] != 1 {
            return None;
        }
        let width = match h[4] {
            1 => 4,
            2 => 8,
            _ => return None,
        };
        let off = word(&h, 24 + 2 * width, width);
        let i = 34 + 3 * width;
        let stride = word(&h, i, 2);
        let count = word(&h, i + 2, 2);
        let names = word(&h, i + 4, 2);
        if off == 0 || count == 0 || stride < 16 + 6 * width {
            return None;
        }
        let len = file.seek(SeekFrom::End(0)).ok()?.try_into().ok()?;
        let mut elf = Self {
            file,
            len,
            width,
            sections: Vec::new(),
            stride,
            names,
        };
        elf.sections = elf.read(off, stride.checked_mul(count)?)?;
        Some(elf)
    }
    fn read(&mut self, off: usize, len: usize) -> Option<Vec<u8>> {
        if off.checked_add(len)? > self.len {
            return None;
        }
        self.file.seek(SeekFrom::Start(off as u64)).ok()?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        let mut section = self.file.by_ref().take(len as u64);
        section.read_to_end(&mut buf).ok()?;
        (buf.len() == len).then_some(buf)
    }
    fn table(&mut self, index: usize) -> Option<Vec<u8>> {
        let s = self.sections.chunks_exact(self.stride).nth(index)?;
        let w = self.width;
        let (off, len) = (word(s, 8 + 2 * w, w), word(s, 8 + 3 * w, w));
        self.read(off, len)
    }
    fn symbols(&mut self, base: usize, out: &mut Symbols) {
        let w = self.width;
        for i in 0..self.sections.len() / self.stride {
            let s = &self.sections[i * self.stride..];
            if !matches!(word(s, 4, 4), 2 | 11) {
                continue;
            }
            let stride = word(s, 16 + 5 * w, w);
            let link = word(s, 8 + 4 * w, 4);
            if stride < 8 + 2 * w {
                continue;
            }
            let (Some(strings), Some(syms)) = (self.table(link), self.table(i)) else {
                continue;
            };
            out.extend(syms.chunks_exact(stride).filter_map(|sym| {
                // NOTYPE, OBJECT (CUDA globals), FUNC. Ignore ARM mapping symbols.
                let value = word(sym, w, w);
                if value == 0 || sym[if w == 8 { 4 } else { 12 }] & 15 > 2 {
                    return None;
                }
                let n = name(&strings, word(sym, 0, 4))?;
                if *n.to_bytes().first()? == b'$' {
                    return None;
                }
                let start = base.checked_add(value)?;
                let end = start.checked_add(word(sym, 2 * w, w))?;
                Some(Symbol {
                    start,
                    end,
                    name: n.to_owned(),
                })
            }));
        }
    }
    fn fatbins(&mut self, mut visit: impl FnMut(usize, usize, bool)) {
        let Some(names) = self.table(self.names) else {
            return;
        };
        let w = self.width;
        for s in self.sections.chunks_exact(self.stride) {
            let wrappers = match name(&names, word(s, 0, 4)) {
                Some(n) if n == c".nv_fatbin" => false,
                Some(n) if n == c".nvFatBinSegment" => true,
                _ => continue,
            };
            let addr = word(s, 8 + w, w);
            let size = word(s, 8 + 3 * w, w);
            if addr != 0 && size != 0 {
                visit(addr, size, wrappers)
            }
        }
    }
}

#[forbid(unsafe_code)]
fn fatbin_size(mut data: &[u8]) -> usize {
    let mut total = 0;
    while data.len() >= 16 && word(data, 0, 4) == 0xba55ed50 {
        let header = word(data, 6, 2);
        let Some(len) = header.checked_add(word(data, 8, 8)) else {
            return 0;
        };
        if header < 16 || len > data.len() || len > MAX_FATBIN - total {
            return 0;
        }
        total += len;
        data = &data[len..];
    }
    total
}

pub const MAX_FATBIN: usize = 512 << 20;
#[forbid(unsafe_code)]
pub fn fatbin(bytes: &[u8]) -> &[u8] {
    &bytes[..fatbin_size(bytes)]
}

#[repr(C)]
struct Phdr {
    kind: u32,
    flags: u32,
    offset: usize,
    vaddr: usize,
    paddr: usize,
    filesz: usize,
    memsz: usize,
    align: usize,
}
#[repr(C)]
struct Module {
    base: usize,
    path: *const c_char,
    headers: *const Phdr,
    count: u16,
}
#[repr(C)]
#[derive(Default)]
struct DlInfo {
    file: *const c_char,
    base: usize,
    name: *const c_char,
    addr: usize,
}
extern "C" {
    fn dl_iterate_phdr(
        cb: unsafe extern "C" fn(&Module, usize, *mut ()) -> i32,
        data: *mut (),
    ) -> i32;
    fn dladdr(addr: usize, info: *mut DlInfo) -> i32;
}
#[derive(Default)]
pub struct Images {
    pub bins: Vec<Vec<u8>>,
    symbols: Symbols,
}
impl Images {
    pub fn scan() -> Self {
        let mut images = Self::default();
        unsafe { dl_iterate_phdr(collect, (&raw mut images).cast()) };
        images.symbols.sort_unstable_by_key(|s| s.start);
        images
    }
    // Copy loader-owned storage before taking the runtime lock.
    pub fn dynamic_symbol(addr: usize) -> Option<CString> {
        let mut info = DlInfo::default();
        if addr == 0
            || unsafe { dladdr(addr, &mut info) } == 0
            || info.addr != addr
            || info.name.is_null()
        {
            return None;
        }
        let name = unsafe { CStr::from_ptr(info.name) };
        (!name.is_empty()).then(|| name.to_owned())
    }
    #[forbid(unsafe_code)]
    pub fn resolve<'a>(
        &'a self,
        addr: usize,
        symbol: Option<&'a CStr>,
    ) -> Option<std::borrow::Cow<'a, [u8]>> {
        let name = symbol.or_else(|| lookup(&self.symbols, addr))?.to_bytes();
        let Some(stub) = name.strip_prefix(b"__device_stub__") else {
            return Some(name.into());
        };
        Some(if stub.is_empty() || stub.starts_with(b"_") {
            stub.into()
        } else {
            [b"_".as_slice(), stub].concat().into()
        })
    }
}
// Copy the live images before the loader releases their mappings. Never run
// transformation passes or call the driver under the loader lock.
unsafe extern "C" fn collect(m: &Module, _: usize, data: *mut ()) -> i32 {
    let images = &mut *data.cast::<Images>();
    let path = if m.path.is_null() || *m.path == 0 {
        c"/proc/self/exe".as_ptr()
    } else {
        m.path
    };
    let path = OsStr::from_bytes(CStr::from_ptr(path).to_bytes());
    let Some(mut elf) = File::open(path).ok().and_then(Elf::open) else {
        return 0;
    };
    elf.symbols(m.base, &mut images.symbols);
    if m.count == 0 {
        return 0;
    }
    // Inspect only readable PT_LOAD extents, including wrapper targets.
    let headers = std::slice::from_raw_parts(m.headers, m.count as usize);
    let available = |addr: usize| {
        headers
            .iter()
            .filter(|h| h.kind == 1 && h.flags & 4 != 0)
            .find_map(|h| {
                let start = m.base.checked_add(h.vaddr)?;
                h.filesz
                    .checked_sub(addr.checked_sub(start)?)
                    .filter(|&n| n > 0)
            })
            .unwrap_or(0)
    };
    let mut send = |addr: usize, size: usize| {
        if size < 16 {
            return;
        }
        let bytes = std::slice::from_raw_parts(addr as *const u8, size.min(MAX_FATBIN));
        let bytes = fatbin(bytes);
        if !bytes.is_empty() {
            images.bins.push(bytes.to_vec())
        }
    };
    elf.fatbins(|offset, len, wrappers| {
        let Some(addr) = m.base.checked_add(offset) else {
            return;
        };
        if len > available(addr) || len > isize::MAX as usize {
            return;
        }
        if !wrappers {
            return send(addr, len);
        }
        let bytes = std::slice::from_raw_parts(addr as *const u8, len);
        for w in bytes.windows(24).step_by(8) {
            if word(w, 0, 4) == 0x466243b1 {
                let p = word(w, 8, 8);
                if p != 0 {
                    send(p, available(p))
                }
            }
        }
    });
    0
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_stub_and_interior_label() {
        // ELF64 header, three section headers, four symbols and their names.
        let mut b = [0u8; 400];
        b[..6].copy_from_slice(b"\x7fELF\x02\x01");
        b[40] = 64;
        b[58] = 64;
        b[60] = 3;
        let names = b"\0_fini\0$x\0__device_stub__Z6kernelPi\0label\0";
        b[128 + 4] = 2;
        b[128 + 25] = 1;
        b[128 + 32] = 96;
        b[128 + 40] = 2;
        b[128 + 56] = 24;
        b[192 + 4] = 3;
        b[192 + 24] = 96;
        b[192 + 25] = 1;
        b[192 + 32] = names.len() as u8;
        b[352..352 + names.len()].copy_from_slice(names);
        for (s, (n, v, size)) in b[256..].as_chunks_mut::<24>().0.iter_mut().zip([
            (1, 0x1000u64, 0),
            (7, 0x2000, 0),
            (10, 0x2000, 64),
            (36, 0x2008, 0),
        ]) {
            s[0] = n;
            s[4] = if n == 1 || n == 10 { 0x12 } else { 0 };
            s[8..16].copy_from_slice(&v.to_le_bytes());
            s[16] = size;
        }
        let mut syms = vec![];
        let base = 0x10000000;
        Elf::open(std::io::Cursor::new(b))
            .unwrap()
            .symbols(base, &mut syms);
        assert_eq!(syms.len(), 3);
        let at = |addr| lookup(&syms, base + addr);
        assert_eq!(at(0x1000), Some(c"_fini"));
        assert_eq!(at(0x1800), None);
        assert_eq!(at(0x2000), Some(c"__device_stub__Z6kernelPi"));
        assert_eq!(at(0x2008), Some(c"label"));
        assert_eq!(at(0x2010), at(0x2000));
        assert_eq!(at(0x2040), None);
    }
    #[test]
    fn concatenated_fatbins_are_bounded() {
        let hdr = *b"\x50\xed\x55\xba\x01\0\x10\0\0\0\0\0\0\0\0\0";
        let mut data = hdr.repeat(2);
        assert_eq!(fatbin_size(&data), 32);
        data[24..].fill(255);
        assert_eq!(fatbin_size(&data), 0);
        assert_eq!(fatbin_size(&data[..15]), 0);
    }
}
