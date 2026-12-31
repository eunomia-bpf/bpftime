#![forbid(unsafe_code)]
//! Read section tables on demand and copy process-resident fatbins via `vm_read`.
//! Debug sections and embedded device images dwarf the host symtab, so never read whole files.
use crate::ffi;
use bpftime_attach_common::elf::{self as host, word};
use bpftime_runtime::{copy_into, return_if, some_or_return};
use std::borrow::Cow;
use std::ffi::{CStr, CString, OsStr};
use std::io::{Read, Seek, SeekFrom};
use std::{fs::File, os::unix::ffi::OsStrExt};

struct Symbol(usize, usize, CString);
type Block = Option<Vec<u8>>;

fn lookup(symbols: &[Symbol], addr: usize) -> Option<&CStr> {
    let tail = &symbols[..symbols.partition_point(|sym| sym.0 <= addr)];
    // Skip interior labels, but never extend a zero-sized symbol to the next one.
    let found = tail.iter().rfind(|sym| sym.0 == addr || sym.1 > sym.0)?;
    (found.0 == addr || addr < found.1).then_some(&found.2)
}

fn open<R: Read + Seek>(
    mut file: R,
) -> Option<host::Sections<Vec<u8>, impl FnMut(usize, usize) -> Block>> {
    let mut hdr = [0; 64];
    file.read_exact(&mut hdr).ok()?;
    let size = usize::try_from(file.seek(SeekFrom::End(0)).ok()?).ok()?;
    host::Sections::open(&hdr, move |off, len| {
        (off.checked_add(len)? <= size).then_some(())?;
        file.seek(SeekFrom::Start(off as u64)).ok()?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        file.by_ref().take(len as u64).read_to_end(&mut buf).ok()?;
        (buf.len() == len).then_some(buf)
    })
}

fn symbol(base: usize, sym: host::Symbol) -> Option<Symbol> {
    // NOTYPE, OBJECT (CUDA globals), FUNC. Ignore ARM mapping symbols.
    (sym.value != 0 && sym.kind <= 2 && !matches!(sym.name.first()?, 0 | b'$')).then_some(())?;
    let name = CStr::from_bytes_until_nul(sym.name).ok()?.to_owned();
    let start = base.checked_add(sym.value)?;
    Some(Symbol(start, start.checked_add(sym.size)?, name))
}

pub(crate) const FATBIN_MAGIC: u32 = 0xba55ed50;
pub(crate) const MAX_FATBIN: usize = 512 << 20;
// Walk concatenated fatbin chunk headers via `read` and return the bounded byte extent.
fn fatbin_len(max: usize, mut read: impl FnMut(usize, &mut [u8; 16]) -> bool) -> Option<usize> {
    let (mut total, mut hdr, limit) = (0usize, [0u8; 16], max.min(MAX_FATBIN));
    while read(total, &mut hdr) && word(&hdr, 0, 4) == FATBIN_MAGIC as usize {
        let header = word(&hdr, 6, 2);
        let step = (header >= 16).then(|| header.checked_add(word(&hdr, 8, 8)))??;
        total = total.checked_add(step).filter(|&next| next <= limit)?;
    }
    Some(total)
}

// Fault-safe, alias-free process-memory reads via Linux `process_vm_readv`.
pub(crate) fn read_exact(addr: usize, len: usize) -> Option<Vec<u8>> {
    return_if!(addr == 0 || len == 0 || len > MAX_FATBIN, None);
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    (copy_into(&mut buf, addr) == 0).then_some(buf)
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn read_word(addr: usize, idx: usize) -> Option<usize> {
    let mut bytes = [0u8; size_of::<usize>()];
    let pos = addr.checked_add(idx.checked_mul(bytes.len())?)?;
    (pos != 0 && copy_into(&mut bytes, pos) == 0).then(|| usize::from_ne_bytes(bytes))
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn read_cstr(addr: usize, max: usize) -> Option<CString> {
    let mut out = Vec::new();
    // Clamp each read to a 4 KiB page boundary so short reads at VMA ends never fail early.
    while addr != 0 && out.len() < max {
        let (cur, start) = (addr.checked_add(out.len())?, out.len());
        out.resize(start + (4096 - (cur & 4095)).min(max - start), 0);
        return_if!(copy_into(&mut out[start..], cur) != 0, None);
        if let Some(nul) = out[start..].iter().position(|&byte| byte == 0) {
            out.truncate(start + nul);
            return CString::new(out).ok();
        }
    }
    None
}
pub(crate) fn read_fatbin(addr: usize, max: usize) -> Option<Vec<u8>> {
    return_if!(addr == 0, None);
    let read = |off, hdr: &mut [u8; 16]| {
        addr.checked_add(off)
            .is_some_and(|p| copy_into(hdr, p) == 0)
    };
    read_exact(addr, fatbin_len(max, read)?)
}

#[derive(Default)]
pub(crate) struct Images {
    pub bins: Vec<Vec<u8>>,
    symbols: Vec<Symbol>,
}
impl Images {
    // Copy the live images before the loader releases their mappings. Never run
    // transformation passes or call the driver under the loader lock.
    pub(crate) fn scan() -> Self {
        let mut images = Self::default();
        ffi::for_each_module(|module, name| {
            let path = if name.is_empty() {
                c"/proc/self/exe"
            } else {
                name
            };
            let file = File::open(OsStr::from_bytes(path.to_bytes())).ok();
            let mut elf = some_or_return!(file.and_then(open), false);
            elf.symbols(|sym| images.symbols.extend(symbol(module.bias, sym)));
            return_if!(module.count == 0, false);
            let bins = &mut images.bins;
            elf.named(|sec, offset, len| {
                let addr = some_or_return!(module.bias.checked_add(offset).filter(|_| offset != 0));
                if sec == c".nv_fatbin" {
                    bins.extend(read_fatbin(addr, len));
                } else if sec == c".nvFatBinSegment" {
                    let bytes = some_or_return!(read_exact(addr, len));
                    for entry in bytes.windows(24).step_by(8) {
                        if word(entry, 0, 4) == 0x466243b1 {
                            bins.extend(read_fatbin(word(entry, 8, 8), MAX_FATBIN));
                        }
                    }
                }
            });
            false
        });
        images.symbols.sort_unstable_by_key(|sym| sym.0);
        images
    }

    pub fn resolve<'a>(&'a self, addr: usize, symbol: Option<&'a CStr>) -> Option<Cow<'a, [u8]>> {
        let name = symbol.or_else(|| lookup(&self.symbols, addr))?.to_bytes();
        let stub = some_or_return!(name.strip_prefix(b"__device_stub__"), Some(name.into()));
        Some(match stub.first() {
            None | Some(b'_') => stub.into(),
            _ => [b"_".as_slice(), stub].concat().into(),
        })
    }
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
            .expect("ok")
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
        let at = |buf: &[u8], off, dst: &mut [u8; 16]| {
            buf.get(off..off + 16).map(|src| dst.copy_from_slice(src))
        };
        let len = |buf: &[u8]| fatbin_len(buf.len(), |off, dst| at(buf, off, dst).is_some());
        assert_eq!(len(&data), Some(32));
        data[24..].fill(255);
        assert_eq!(len(&data), None);
        assert_eq!(len(&data[..15]), Some(0));
    }
    #[test]
    fn readable_mapping_with_non_utf8_path() {
        let mut input = &b"1000-2000 r--p 00000000 00:01 42 /tmp/\xff\n\
                          2000-3000 r--p 00000000 00:01 43 /next\n"[..];
        let (_, len) =
            bpftime_attach_common::maps::readable(0x1800, 1, |buf| input.read(buf).expect("read"))
                .expect("readable test mapping");
        assert_eq!(0x1800 + len, 0x2000);
    }
}
