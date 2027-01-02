#![forbid(unsafe_code)]
//! Read section tables on demand and copy process-resident fatbins via `vm_read`.
//! Debug sections and embedded device images dwarf the host symtab, so never read whole files.
use crate::ffi::{self, Bytes, CStrBuf};
use bpftime_attach_common::{
    elf::{self as host, word},
    linux::OwnedFd,
};
use bpftime_runtime::{copy_into, return_if, some_or_return};
use core::ffi::CStr;

struct Symbol(usize, usize, CStrBuf);
type Block = Option<Bytes>;

fn swap_pair(syms: &mut [Symbol], first: usize, second: usize) {
    let (low, high) = if first < second {
        (first, second)
    } else {
        (second, first)
    };
    return_if!(low == high);
    let Some((left, right)) = syms.split_at_mut_checked(high) else {
        return;
    };
    if let (Some(left_sym), Some(right_sym)) = (left.get_mut(low), right.first_mut()) {
        core::mem::swap(left_sym, right_sym);
    }
}

// Panic-free O(n log n) heapsort; stdlib `sort_unstable_by_key` emits `panic_on_ord_violation`.
fn sort_symbols(syms: &mut [Symbol]) {
    fn sift(syms: &mut [Symbol], mut root: usize, len: usize) {
        while let Some(mut best) = root.checked_mul(2).and_then(|val| val.checked_add(1)) {
            return_if!(best >= len);
            if best + 1 < len
                && syms
                    .get(best + 1)
                    .zip(syms.get(best))
                    .is_some_and(|(right, left)| right.0 > left.0)
            {
                best += 1;
            }
            return_if!(syms
                .get(root)
                .zip(syms.get(best))
                .is_none_or(|(parent, child)| parent.0 >= child.0));
            swap_pair(syms, root, best);
            root = best;
        }
    }
    for start in (0..syms.len() / 2).rev() {
        sift(syms, start, syms.len());
    }
    for end in (1..syms.len()).rev() {
        swap_pair(syms, 0, end);
        sift(syms, 0, end);
    }
}

fn lookup(symbols: &[Symbol], addr: usize) -> Option<&CStr> {
    let tail = symbols.get(..symbols.partition_point(|sym| sym.0 <= addr))?;
    // Skip interior labels, but never extend a zero-sized symbol to the next one.
    let found = tail.iter().rfind(|sym| sym.0 == addr || sym.1 > sym.0)?;
    (found.0 == addr || addr < found.1).then_some(&*found.2)
}

fn open(
    size: usize,
    mut read_at: impl FnMut(usize, &mut [u8]) -> bool,
) -> Option<host::Sections<Bytes, impl FnMut(usize, usize) -> Block>> {
    let mut hdr = [0; 64];
    read_at(0, &mut hdr).then_some(())?;
    host::Sections::open(&hdr, move |off, len| {
        (off.checked_add(len)? <= size).then_some(())?;
        let mut buf = Bytes::with_len(len)?;
        read_at(off, &mut buf).then_some(buf)
    })
}

fn symbol(base: usize, sym: host::Symbol) -> Option<Symbol> {
    // NOTYPE, OBJECT (CUDA globals), FUNC. Ignore ARM mapping symbols.
    (sym.value != 0 && sym.kind <= 2 && !matches!(sym.name.first()?, 0 | b'$')).then_some(())?;
    let name = CStrBuf::from_bytes(CStr::from_bytes_until_nul(sym.name).ok()?.to_bytes())?;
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
pub(crate) fn read_exact(addr: usize, len: usize) -> Option<Bytes> {
    return_if!(addr == 0 || len == 0 || len > MAX_FATBIN, None);
    let mut buf = Bytes::with_len(len)?;
    (copy_into(&mut buf, addr) == 0).then_some(buf)
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn read_word(addr: usize, idx: usize) -> Option<usize> {
    let mut bytes = [0u8; size_of::<usize>()];
    let pos = addr.checked_add(idx.checked_mul(bytes.len())?)?;
    (pos != 0 && copy_into(&mut bytes, pos) == 0).then(|| usize::from_ne_bytes(bytes))
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn read_cstr(addr: usize, max: usize) -> Option<CStrBuf> {
    let mut out = Bytes::new();
    // Clamp each read to a 4 KiB page boundary so short reads at VMA ends never fail early.
    while addr != 0 && out.len() < max {
        let (cur, start) = (addr.checked_add(out.len())?, out.len());
        let step = (4096 - (cur & 4095)).min(max - start);
        out.resize(start + step, 0)?;
        return_if!(copy_into(out.get_mut(start..)?, cur) != 0, None);
        if let Some(nul) = out.get(start..)?.iter().position(|&b| b == 0) {
            out.truncate(start + nul);
            return CStrBuf::from_bytes(&out);
        }
    }
    None
}
pub(crate) fn read_fatbin(addr: usize, max: usize) -> Option<Bytes> {
    return_if!(addr == 0, None);
    let read = |off, hdr: &mut [u8; 16]| {
        addr.checked_add(off)
            .is_some_and(|pointer| copy_into(hdr, pointer) == 0)
    };
    read_exact(addr, fatbin_len(max, read)?)
}

#[derive(Default)]
pub(crate) struct Images {
    pub exe_bins: ffi::Buf<Bytes>,
    pub lib_bins: ffi::Buf<Bytes>,
    symbols: ffi::Buf<Symbol>,
}

impl Images {
    // Copy the live images before the loader releases their mappings. Never run
    // transformation passes or call the driver under the loader lock.
    pub(crate) fn scan() -> Self {
        let mut images = Self::default();
        ffi::for_each_module(|module, name| {
            let is_executable = name.is_empty() || name == c"/proc/self/exe";
            let path = if name.is_empty() {
                c"/proc/self/exe"
            } else {
                name
            };
            let fd = some_or_return!(OwnedFd::open(path, 0), false);
            let size = ffi::file_size(&fd).unwrap_or(0);
            let mut elf = some_or_return!(
                open(size, |off, dst| ffi::pread_exact(&fd, off, dst)),
                false
            );
            elf.symbols(|sym| {
                if let Some(symbol) = symbol(module.bias, sym) {
                    let _ = images.symbols.push(symbol);
                }
            });
            return_if!(module.count == 0, false);
            let bins = if is_executable {
                &mut images.exe_bins
            } else {
                &mut images.lib_bins
            };
            elf.named(|sec, offset, len| {
                let addr = some_or_return!(module.bias.checked_add(offset).filter(|_| offset != 0));
                if sec == c".nv_fatbin" {
                    if let Some(bin) = read_fatbin(addr, len) {
                        let _ = bins.push(bin);
                    }
                } else if sec == c".nvFatBinSegment" {
                    let bytes = some_or_return!(read_exact(addr, len));
                    for entry in bytes.windows(24).step_by(8) {
                        if word(entry, 0, 4) == 0x466243b1 {
                            if let Some(bin) = read_fatbin(word(entry, 8, 8), MAX_FATBIN) {
                                let _ = bins.push(bin);
                            }
                        }
                    }
                }
            });
            false
        });
        sort_symbols(&mut images.symbols);
        images
    }

    pub fn resolve<'a>(&'a self, addr: usize, symbol: Option<&'a CStr>) -> Option<Resolved<'a>> {
        let name = symbol.or_else(|| lookup(&self.symbols, addr))?.to_bytes();
        let Some(stub) = name.strip_prefix(b"__device_stub__") else {
            return Some(Resolved::Borrowed(name));
        };
        match stub.first() {
            None | Some(b'_') => Some(Resolved::Borrowed(stub)),
            _ => Some(Resolved::Owned(Bytes::concat(&[b"_", stub])?)),
        }
    }
}

pub(crate) enum Resolved<'a> {
    Borrowed(&'a [u8]),
    Owned(Bytes),
}
impl core::ops::Deref for Resolved<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;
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
        let mut syms = Vec::new();
        let base = 0x10000000;
        open(b.len(), |off, dst| {
            let Some(src) = b.get(off..off + dst.len()) else {
                return false;
            };
            dst.copy_from_slice(src);
            true
        })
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
        use std::io::Read;
        let mut input = &b"1000-2000 r--p 00000000 00:01 42 /tmp/\xff\n\
                          2000-3000 r--p 00000000 00:01 43 /next\n"[..];
        let (_, len) =
            bpftime_attach_common::maps::readable(0x1800, 1, |buf| input.read(buf).expect("read"))
                .expect("readable test mapping");
        assert_eq!(0x1800 + len, 0x2000);
    }
}
