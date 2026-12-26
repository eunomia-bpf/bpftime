//! Read section tables on demand. Debug sections and embedded device images
//! can dwarf the host symbol table, so never read the entire executable.
use bpftime_attach_common::{elf as host, maps};
use bpftime_runtime::{return_if, some_or_return};
use host::word;
use std::borrow::Cow;
use std::ffi::{CStr, CString, OsStr};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;

struct Symbol {
    start: usize,
    end: usize,
    name: CString,
}
type Block = Option<Vec<u8>>;

fn lookup(symbols: &[Symbol], addr: usize) -> Option<&CStr> {
    let n = symbols.partition_point(|s| s.start <= addr);
    // Skip interior labels, but never extend a zero-sized symbol to the next one.
    let mut prev = symbols[..n].iter().rev();
    let s = prev.find(|s| s.start == addr || s.end > s.start)?;
    (s.start == addr || addr < s.end).then_some(&s.name)
}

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

fn symbol(base: usize, s: host::Symbol) -> Option<Symbol> {
    // NOTYPE, OBJECT (CUDA globals), FUNC. Ignore ARM mapping symbols.
    (s.value != 0 && s.kind <= 2 && !matches!(s.name.first()?, 0 | b'$')).then_some(())?;
    let name = CStr::from_bytes_until_nul(s.name).ok()?.to_owned();
    let start = base.checked_add(s.value)?;
    let end = start.checked_add(s.size)?;
    Some(Symbol { start, end, name })
}

/// # Safety
/// The readable extent at `addr` (up to `max` bytes, stopping once `need` bytes are covered)
/// must stay live and immutable during `f`.
#[allow(unsafe_code)]
pub(crate) unsafe fn with_mapped<R>(
    addr: usize,
    need: usize,
    max: usize,
    f: impl FnOnce(&[u8]) -> R,
) -> Option<R> {
    return_if!(addr == 0 || max == 0 || max > isize::MAX as usize, None);
    let (_, available) = maps::readable(addr, need as u64, maps::reader())?;
    let len = max.min(available);
    (len > 0).then(|| f(unsafe { std::slice::from_raw_parts(addr as *const u8, len) }))
}

pub(crate) const FATBIN_MAGIC: u32 = 0xba55ed50;
pub(crate) const MAX_FATBIN: usize = 512 << 20;
pub(crate) fn fatbin(bytes: &[u8]) -> &[u8] {
    let mut data = bytes;
    while data.len() >= 16 && word(data, 0, 4) == FATBIN_MAGIC as usize {
        let header = word(data, 6, 2);
        let len = some_or_return!(header.checked_add(word(data, 8, 8)), &[]);
        return_if!(header < 16 || len > data.len(), &[]);
        data = &data[len..];
        return_if!(bytes.len() - data.len() > MAX_FATBIN, &[]);
    }
    &bytes[..bytes.len() - data.len()]
}

#[derive(Default)]
pub(crate) struct Images {
    pub bins: Vec<Vec<u8>>,
    symbols: Vec<Symbol>,
}
#[allow(unsafe_code)]
impl Images {
    pub(crate) fn scan() -> Self {
        let mut images = Self::default();
        unsafe { host::dl_iterate_phdr(collect, (&raw mut images).cast()) };
        images.symbols.sort_unstable_by_key(|s| s.start);
        images
    }
    // Copy loader-owned storage before taking the runtime lock.
    pub(crate) fn dynamic_symbol(addr: usize) -> Option<CString> {
        let addr = addr as crate::Addr;
        let mut info = host::DlInfo::default();
        // dladdr fills info and owns the returned NUL-terminated name.
        let rc = unsafe { host::dladdr(addr, &mut info) };
        return_if!(addr.is_null() || rc == 0, None);
        return_if!(info.addr != addr || info.name.is_null(), None);
        let name = unsafe { CStr::from_ptr(info.name) };
        (!name.is_empty()).then(|| name.to_owned())
    }
    pub fn resolve<'a>(&'a self, addr: usize, symbol: Option<&'a CStr>) -> Option<Cow<'a, [u8]>> {
        let name = symbol.or_else(|| lookup(&self.symbols, addr))?.to_bytes();
        let stub = some_or_return!(name.strip_prefix(b"__device_stub__"), Some(name.into()));
        Some(if stub.is_empty() || stub.starts_with(b"_") {
            stub.into()
        } else {
            [b"_".as_slice(), stub].concat().into()
        })
    }
}
// Copy the live images before the loader releases their mappings. Never run
// transformation passes or call the driver under the loader lock.
#[allow(unsafe_code)]
extern "C" fn collect(m: &host::Module, _: usize, data: crate::Addr) -> i32 {
    let images = unsafe { &mut *data.cast::<Images>() };
    // The loader supplies a NUL-terminated name or a null/empty main image.
    let path = unsafe { m.name.as_ref().map(|_| CStr::from_ptr(m.name)) };
    let path = path.filter(|p| !p.is_empty()).unwrap_or(c"/proc/self/exe");
    let path = OsStr::from_bytes(path.to_bytes());
    let mut elf = some_or_return!(File::open(path).ok().and_then(open), 0);
    elf.symbols(|s| images.symbols.extend(symbol(m.bias, s)));
    return_if!(m.count == 0, 0);
    let mut send = |bytes: &[u8]| {
        let bin = fatbin(bytes);
        if !bin.is_empty() {
            images.bins.push(bin.to_vec());
        }
    };
    elf.named(|name, offset, len| {
        return_if!(offset == 0 || (name != c".nv_fatbin" && name != c".nvFatBinSegment"));
        let Some(addr) = m.bias.checked_add(offset) else {
            return;
        };
        let inspect = |bytes: &[u8]| {
            return_if!(bytes.len() != len);
            return_if!(name == c".nv_fatbin", send(bytes));
            for w in bytes.windows(24).step_by(8) {
                if word(w, 0, 4) == 0x466243b1 {
                    let target = word(w, 8, 8);
                    // SAFETY: loader lock keeps the wrapper target mapped and immutable.
                    unsafe { with_mapped(target, MAX_FATBIN, MAX_FATBIN, &mut send) };
                }
            }
        };
        // SAFETY: loader lock keeps the module section mapped and immutable during `inspect`.
        unsafe { with_mapped(addr, len, len, inspect) };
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
        assert_eq!(fatbin(&data).len(), 32);
        data[24..].fill(255);
        assert_eq!(fatbin(&data).len(), 0);
        assert_eq!(fatbin(&data[..15]).len(), 0);
    }
    #[test]
    fn readable_mapping_with_non_utf8_path() {
        let mut input = &b"1000-2000 r--p 00000000 00:01 42 /tmp/\xff\n\
                          2000-3000 r--p 00000000 00:01 43 /next\n"[..];
        let (_, len) = maps::readable(0x1800, 1, |b| input.read(b).unwrap()).unwrap();
        assert_eq!(0x1800 + len, 0x2000);
    }
}
