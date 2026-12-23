//! Read section tables on demand. Debug sections and embedded device images
//! can dwarf the host symbol table, so never read the entire executable.
#[path = "../../common/src/elf.rs"]
#[allow(dead_code)]
mod host;
use host::word;
use std::ffi::{c_char, CStr, CString, OsStr};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;

struct Symbol {
    start: usize,
    end: usize,
    name: CString,
}
type Block = Option<Vec<u8>>;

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

#[forbid(unsafe_code)]
fn open(
    mut file: impl Read + Seek,
) -> Option<host::Sections<Vec<u8>, impl FnMut(usize, usize) -> Block>> {
    let mut h = [0; 64];
    file.read_exact(&mut h).ok()?;
    let size = usize::try_from(file.seek(SeekFrom::End(0)).ok()?).ok()?;
    host::Sections::open(&h, move |off, len| {
        (off.checked_add(len)? <= size).then_some(())?;
        file.seek(SeekFrom::Start(off as u64)).ok()?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        file.by_ref().take(len as u64).read_to_end(&mut buf).ok()?;
        (buf.len() == len).then_some(buf)
    })
}

#[forbid(unsafe_code)]
fn symbol(base: usize, s: host::Symbol) -> Option<Symbol> {
    // NOTYPE, OBJECT (CUDA globals), FUNC. Ignore ARM mapping symbols.
    (s.value != 0 && s.kind <= 2 && !matches!(s.name.first()?, 0 | b'$')).then_some(())?;
    let name = CStr::from_bytes_until_nul(s.name).ok()?;
    let start = base.checked_add(s.value)?;
    Some(Symbol {
        start,
        end: start.checked_add(s.size)?,
        name: name.to_owned(),
    })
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
struct Module {
    base: usize,
    path: *const c_char,
    headers: *const host::Phdr,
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
    fn dladdr(addr: usize, info: &mut DlInfo) -> i32;
}
#[derive(Default)]
pub struct Images {
    pub bins: Vec<Vec<u8>>,
    symbols: Vec<Symbol>,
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
        // dladdr fills info and owns the returned NUL-terminated name.
        let name = unsafe {
            (addr != 0
                && dladdr(addr, &mut info) != 0
                && info.addr == addr
                && !info.name.is_null())
            .then_some(())?;
            CStr::from_ptr(info.name)
        };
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
        c"/proc/self/exe"
    } else {
        CStr::from_ptr(m.path)
    };
    let path = OsStr::from_bytes(path.to_bytes());
    let Some(mut elf) = File::open(path).ok().and_then(open) else {
        return 0;
    };
    elf.symbols(|s| images.symbols.extend(symbol(m.base, s)));
    if m.count == 0 {
        return 0;
    }
    // Inspect only readable PT_LOAD extents, including wrapper targets.
    let headers = std::slice::from_raw_parts(m.headers, m.count as usize);
    // Borrow only the readable part of this image until the callback returns.
    let mapped = |addr: usize, size: usize| {
        (addr != 0 && size <= isize::MAX as usize).then_some(())?;
        headers
            .iter()
            .map(host::program)
            .filter(|h| h.kind == 1 && h.flags & 4 != 0)
            .find_map(|h| {
                let start = m.base.checked_add(h.vaddr)?;
                h.filesz
                    .checked_sub(addr.checked_sub(start)?)
                    .filter(|&n| n > 0)
            })
            .and_then(|n| {
                let len = n.min(size);
                addr.checked_add(len)?;
                Some(std::slice::from_raw_parts(addr as *const u8, len))
            })
    };
    let mut send = |bytes: &[u8]| {
        let bin = fatbin(bytes);
        if !bin.is_empty() {
            images.bins.push(bin.to_vec());
        }
    };
    elf.named(|name, offset, len| {
        if offset == 0 || (name != c".nv_fatbin" && name != c".nvFatBinSegment") {
            return;
        }
        let Some(addr) = m.base.checked_add(offset) else {
            return;
        };
        let Some(bytes) = mapped(addr, len).filter(|b| b.len() == len) else {
            return;
        };
        if name == c".nv_fatbin" {
            return send(bytes);
        }
        for w in bytes.windows(24).step_by(8) {
            if word(w, 0, 4) == 0x466243b1 {
                if let Some(bin) = mapped(word(w, 8, 8), MAX_FATBIN) {
                    send(bin);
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
        open(std::io::Cursor::new(b))
            .unwrap()
            .symbols(|s| syms.extend(symbol(base, s)));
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
