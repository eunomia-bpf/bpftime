// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use os::{PROT_EXEC, PROT_READ, PROT_WRITE};

#[cfg(test)]
use faults::mprotect;
#[cfg(not(test))]
use os::mprotect;
#[cfg(test)]
#[path = "../tests/unit/faults_test.rs"]
mod faults;

#[derive(Clone, Copy, PartialEq)]
pub struct Instruction {
    pub orig: u32,
    pub len: usize,
    pub trap: u32,
    pub emulate: bool,
}

#[derive(Default)]
struct Page {
    base: usize,
    size: u32,
    prot: i32,
}

// Return the original permissions and the number of contiguous readable
// bytes from addr. Adjacent mappings can have different write/execute bits.
fn mapping(addr: usize) -> Option<(i32, usize)> {
    let maps = OwnedFd::open(c"/proc/self/maps", 0)?;
    read_mapping(addr, |buf| maps.read(buf))
}

fn read_mapping(addr: usize, fill: impl FnMut(&mut [u8]) -> usize) -> Option<(i32, usize)> {
    let mut prot = None;
    let mut end = addr as u64;
    bpftime_attach_common::headers::<512>(fill, |lo, hi, [r, w, x, _], _| {
        return_if!(hi <= end, false);
        return_if!(lo > end, true);
        prot.get_or_insert_with(|| {
            (i32::from(r == b'r') * PROT_READ)
                | (i32::from(w == b'w') * PROT_WRITE)
                | (i32::from(x == b'x') * PROT_EXEC)
        });
        return_if!(r != b'r', true);
        end = hi;
        false
    });
    prot.map(|prot| (prot, end as usize - addr))
}

#[test]
fn mapping_ignores_pathname_continuations() {
    use std::io::Read;
    let mut input = [b'x'; 1024];
    let header = b"0800-1000 r-xp 00000000 00:00 0 /";
    input[..header.len()].copy_from_slice(header);
    let tail = b"1000-2000 r-xp 0 00:00 0\n1000-2000 ---p 0 00:00 0\n";
    input[512..512 + tail.len()].copy_from_slice(tail);
    let mut bytes = &input[..];
    assert_eq!(
        read_mapping(0x1000, |buf| bytes.read(buf).unwrap()),
        Some((0, 0))
    );
}

pub fn page_size() -> Result<u32, i32> {
    let size = os::getpagesize();
    (size >= 4).then_some(size as u32).ok_or(-os::EIO)
}

impl Page {
    fn set(&self, extra: i32) -> bool {
        unsafe { mprotect(self.base as Ptr, self.size as usize, self.prot | extra) == 0 }
    }
}

// Restore only the successfully opened prefix, in acquisition order.
// Even a successful retry must propagate the first restoration error.
struct Writable<'a>(&'a [Page], &'a mut bool);
impl Drop for Writable<'_> {
    fn drop(&mut self) {
        for page in self.0 {
            if !page.set(0) {
                *self.1 = true;
                page.set(0);
            }
        }
    }
}

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
pub fn slot(size: u32, insn: Option<Instruction>) -> Result<MappedRegion, i32> {
    let size = size as usize;
    let n = insn.map_or(0, |i| i.len);
    return_if!(n.saturating_add(4) > size, Err(-os::EIO));
    let page = MappedRegion::writable(size)?;
    let p = page.as_ptr();
    // Both words fit in the fresh page; the breakpoint need not be aligned.
    unsafe {
        if let Some(i) = insn {
            p.cast::<u32>().write(i.orig);
        }
        p.add(n).cast::<u32>().write_unaligned(arch::BREAK);
        flush(p as usize, n + 4);
        (mprotect(p.cast(), size, PROT_READ | PROT_EXEC) == 0)
            .then_some(page)
            .ok_or(-os::EIO)
    }
}

pub struct Code {
    pub older: Option<&'static Code>,
    pub calls: AtomicPtr<Dispatch>,
    pub addr: usize,
    pub insn: Instruction,
    pub slot: Option<MappedRegion>,
    pages: [Page; 2],
    pub armed: AtomicBool,
    dirty: AtomicBool,
}

impl Code {
    pub fn new(addr: usize, insn: Instruction, prot: i32) -> Result<Self, i32> {
        let size = page_size()?;
        let len = size as usize;
        let base = addr & !(len - 1);
        let mut pages = [Page { base, size, prot }, Page::default()];
        if !cfg!(target_arch = "x86_64") && addr - base + insn.len > len {
            let base = base.checked_add(len).ok_or(-os::EIO)?;
            let (prot, _) = mapping(base).ok_or(-os::EIO)?;
            pages[1] = Page { base, size, prot };
        }
        let slot = (!insn.emulate)
            .then(|| slot(size, Some(insn)))
            .transpose()?;
        Ok(Self {
            older: unsafe { CODE.load(Acquire).as_ref() },
            calls: AtomicPtr::default(),
            addr,
            insn,
            slot,
            pages,
            armed: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
        })
    }
    pub fn matches(&self, pc: usize) -> bool {
        let slot = self.slot.as_ref();
        pc == self.addr || slot.is_some_and(|m| pc == m.as_ptr() as usize + self.insn.len)
    }
    fn pages(&self) -> &[Page] {
        &self.pages[..1 + usize::from(self.pages[1].size != 0)]
    }
    pub fn repair(&self) -> Result<(), i32> {
        if self.dirty.load(Relaxed) {
            return_if!(!self.pages().iter().all(|p| p.set(0)), Err(-os::EIO));
            self.dirty.store(false, Relaxed);
        }
        Ok(())
    }
    // Track actual instruction and permission state separately.
    pub unsafe fn write(&self, arm: bool) -> Result<(), i32> {
        return_if!(arm == self.armed.load(Relaxed), self.repair());
        let pages = self.pages();
        let n = pages.iter().take_while(|p| p.set(PROT_WRITE)).count();
        let mut failed = n != pages.len();
        let writable = Writable(&pages[..n], &mut failed);
        if n == pages.len() {
            let i = self.insn;
            unsafe { patch(self.addr, if arm { i.trap } else { i.orig }, i.len) };
            self.armed.store(arm, Relaxed);
        }
        drop(writable);
        self.dirty.store(failed, Relaxed);
        (!failed).then_some(()).ok_or(-os::EIO)
    }
}

// Keep the permissions from the same scan that bounds the fetch. A split
// instruction can span distinct mappings, so read each byte independently.
pub unsafe fn decode(addr: usize) -> Result<(Instruction, i32), i32> {
    let (prot, limit) = mapping(addr).ok_or(-os::EIO)?;
    let byte =
        |i: usize| (addr != 0 && i < limit).then(|| unsafe { ((addr + i) as *const u8).read() });
    #[cfg(target_arch = "x86_64")]
    let insn = arch::decode(byte);
    #[cfg(not(target_arch = "x86_64"))]
    let insn = instruction(addr, byte);
    Ok((insn.ok_or(-os::EOPNOTSUPP)?, prot))
}

#[cfg(not(target_arch = "x86_64"))]
fn instruction(addr: usize, byte: impl Fn(usize) -> Option<u8>) -> Option<Instruction> {
    let alignment = if cfg!(target_arch = "aarch64") { 4 } else { 2 };
    return_if!(!addr.is_multiple_of(alignment), None);
    let lo = [byte(0)?, byte(1)?];
    #[cfg(target_arch = "riscv64")]
    return_if!(lo[0] & 3 != 3, arch::decode(u16::from_ne_bytes(lo).into()));
    arch::decode(u32::from_ne_bytes([lo[0], lo[1], byte(2)?, byte(3)?]))
}
#[cfg(target_arch = "x86_64")]
fn flush(_: usize, _: usize) {}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn flush(addr: usize, len: usize) {
    extern "C" {
        #[cfg(target_arch = "aarch64")]
        fn __clear_cache(begin: usize, end: usize);
        #[cfg(target_arch = "riscv64")]
        fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    }
    unsafe {
        #[cfg(target_arch = "aarch64")]
        __clear_cache(addr, addr + len);
        #[cfg(target_arch = "riscv64")]
        __riscv_flush_icache(addr, addr + len, 0);
    }
}

unsafe fn patch(addr: usize, data: u32, len: usize) {
    #[cfg(target_arch = "riscv64")]
    if len == 2 || addr & 3 != 0 {
        let half = |p, v| unsafe {
            AtomicU16::from_ptr(p as *mut u16).store(v, Release);
            flush(addr, len);
        };
        if len == 4 {
            // Every intermediate fetch must see a complete compressed trap.
            #[cfg(test)]
            SPLITS.fetch_add(1, Relaxed);
            half(addr, arch::COMPRESSED as u16);
            half(addr + 2, (data >> 16) as u16);
        }
        return half(addr, data as u16);
    }
    #[cfg(target_arch = "x86_64")]
    type Word = AtomicU8;
    #[cfg(not(target_arch = "x86_64"))]
    type Word = AtomicU32;
    unsafe {
        Word::from_ptr(addr as *mut _).store(data as _, SeqCst);
        flush(addr, len);
    }
}

#[test]
fn decode_at_unreadable_boundary() {
    unsafe {
        let size = os::getpagesize() as usize;
        let pages = MappedRegion::writable(2 * size).unwrap();
        let ptr = pages.as_ptr().cast::<core::ffi::c_void>();
        let end = ptr.add(size);
        assert_eq!(mprotect(end, size, 0), 0);
        // Each suffix needs more bytes on x86. On RISC-V, 0x83 starts a 32-bit instruction.
        end.sub(3).cast::<[u8; 3]>().write([0x48, 0x83, 0x48]);
        for k in 0..=3 {
            assert!(decode(end as usize - k).is_err());
        }

        // The second page is now readable but belongs to a different mapping.
        assert_eq!(mprotect(end, size, PROT_READ), 0);
        assert!(mapping(end as usize - 1).unwrap().1 > size);
    }
}
