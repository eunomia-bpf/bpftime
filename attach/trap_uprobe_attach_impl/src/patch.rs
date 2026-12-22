// SPDX-License-Identifier: MIT
use super::*;
#[cfg(test)]
use os::MAP_FAILED;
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
    size: usize,
    prot: i32,
}

// Return the original permissions and the number of contiguous readable
// bytes from addr. Adjacent mappings can have different write/execute bits.
fn mapping(addr: usize) -> Option<(i32, usize)> {
    unsafe {
        let maps = os::fopen(c"/proc/self/maps".as_ptr(), c"re".as_ptr());
        if maps.is_null() {
            return None;
        }
        let result = read_mapping(addr, maps);
        os::fclose(maps);
        result
    }
}

unsafe fn read_mapping(addr: usize, maps: Ptr) -> Option<(i32, usize)> {
    let mut line = [0; 512];
    let mut prot = None;
    let mut end = addr;
    let mut at_line_start = true;
    while !os::fgets(line.as_mut_ptr(), 512, maps).is_null() {
        // A long pathname may span multiple reads and resemble a mapping header.
        let parse = at_line_start;
        at_line_start = core::ffi::CStr::from_ptr(line.as_ptr())
            .to_bytes()
            .contains(&b'\n');
        if !parse {
            continue;
        }
        let (mut lo, mut hi) = (0usize, 0usize);
        let mut flags = [0u8; 5];
        let format = c"%lx-%lx %4s".as_ptr();
        let fields = os::sscanf(line.as_ptr(), format, &mut lo, &mut hi, flags.as_mut_ptr());
        if fields != 3 || hi <= addr {
            continue;
        }
        if lo > end {
            break;
        }
        prot.get_or_insert_with(|| {
            (i32::from(flags[0] == b'r') * PROT_READ)
                | (i32::from(flags[1] == b'w') * PROT_WRITE)
                | (i32::from(flags[2] == b'x') * PROT_EXEC)
        });
        if flags[0] != b'r' {
            break;
        }
        end = hi;
    }
    prot.map(|prot| (prot, end - addr))
}

#[test]
fn mapping_ignores_pathname_continuations() {
    extern "C" {
        fn fmemopen(buf: Ptr, size: usize, mode: Str) -> Ptr;
    }

    let mut input = [b'x'; 1024];
    let header = b"0800-1000 r-xp 00000000 00:00 0 /";
    input[..header.len()].copy_from_slice(header);
    let tail = b"1000-2000 r-xp\n1000-2000 ---p\n";
    input[511..511 + tail.len()].copy_from_slice(tail);
    unsafe {
        let maps = fmemopen(input.as_mut_ptr().cast(), 511 + tail.len(), c"r".as_ptr());
        assert!(!maps.is_null());
        let result = read_mapping(0x1000, maps);
        os::fclose(maps);
        assert_eq!(result, Some((0, 0)));
    }
}

fn page_size() -> Result<usize, i32> {
    let size = unsafe { os::getpagesize() };
    (size >= 4).then_some(size as usize).ok_or(-os::EIO)
}

impl Page {
    fn capture(base: usize, size: usize) -> Result<Self, i32> {
        let (prot, _) = mapping(base).ok_or(-os::EIO)?;
        Ok(Page { base, size, prot })
    }
    fn set(&self, extra: i32) -> Result<(), i32> {
        let rc = unsafe { mprotect(self.base as Ptr, self.size, self.prot | extra) };
        (rc == 0).then_some(()).ok_or(-os::EIO)
    }
}

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
pub fn slot(insn: Option<Instruction>) -> Result<usize, i32> {
    let size = page_size()?;
    let n = insn.map_or(0, |i| i.len);
    if n > size - 4 {
        return Err(-os::EIO);
    }
    let p = os::writable(size)?;
    // Both words fit in the fresh page; the breakpoint need not be aligned.
    unsafe {
        if let Some(i) = insn {
            p.cast::<u32>().write(i.orig);
        }
        p.add(n).cast::<u32>().write_unaligned(arch::BREAK);
        flush(p as usize, n + 4);
        if mprotect(p, size, PROT_READ | PROT_EXEC) != 0 {
            os::munmap(p, size);
            return Err(-os::EIO);
        }
    }
    Ok(p as usize)
}

pub struct Code {
    pub addr: usize,
    pub insn: Instruction,
    pub slot: usize,
    pages: [Page; 2],
    pub armed: AtomicBool,
    dirty: AtomicBool,
}

impl Code {
    pub unsafe fn new(addr: usize) -> Result<Self, i32> {
        let size = page_size()?;
        let base = addr & !(size - 1);
        let mut pages = [Page::capture(base, size)?, Page::default()];
        let insn = decode(addr).ok_or(-os::EOPNOTSUPP)?;
        if !cfg!(target_arch = "x86_64") && addr - base + insn.len > size {
            pages[1] = Page::capture(base + size, size)?;
        }
        let slot = if insn.emulate { 0 } else { slot(Some(insn))? };
        Ok(Self {
            addr,
            insn,
            slot,
            pages,
            armed: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
        })
    }
    fn pages(&self) -> impl Iterator<Item = &Page> {
        self.pages.iter().filter(|p| p.size != 0)
    }
    pub fn repair(&self) -> Result<(), i32> {
        if self.dirty.load(Relaxed) {
            self.pages().try_for_each(|page| page.set(0))?;
            self.dirty.store(false, Relaxed);
        }
        Ok(())
    }
    // Track actual instruction and permission state separately. Even a
    // successful retry must propagate the original restoration error.
    pub unsafe fn write(&self, arm: bool) -> Result<(), i32> {
        if arm && self.armed.load(Relaxed) {
            return Ok(());
        }
        let mut writable = 0;
        let mut result = self.pages().try_for_each(|page| {
            page.set(PROT_WRITE)?;
            writable += 1;
            Ok(())
        });
        if result.is_ok() {
            let i = self.insn;
            patch(self.addr, if arm { i.trap } else { i.orig }, i.len);
            self.armed.store(arm, Relaxed);
        }
        for page in self.pages().take(writable) {
            if let Err(err) = page.set(0) {
                result = Err(err);
                let _ = page.set(0);
            }
        }
        self.dirty.store(result.is_err(), Relaxed);
        result
    }
}

// Fetch only the bytes required by the instruction, including at a page end.
pub unsafe fn decode(addr: usize) -> Option<Instruction> {
    let (_, limit) = mapping(addr)?;
    #[cfg(target_arch = "x86_64")]
    return arch::decode(|offset| (offset < limit).then(|| (addr as *const u8).add(offset).read()));

    #[cfg(target_arch = "aarch64")]
    if addr & 3 != 0 {
        return None;
    }
    #[cfg(target_arch = "riscv64")]
    {
        if addr & 1 != 0 || limit < 2 {
            return None;
        }
        let half = (addr as *const u16).read() as u32;
        if half & 3 != 3 {
            return arch::decode(half);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    (limit >= 4)
        .then(|| (addr as *const u32).read_unaligned())
        .and_then(arch::decode)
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
    #[cfg(target_arch = "aarch64")]
    __clear_cache(addr, addr + len);
    #[cfg(target_arch = "riscv64")]
    __riscv_flush_icache(addr, addr + len, 0);
}

unsafe fn patch(addr: usize, data: u32, len: usize) {
    #[cfg(target_arch = "riscv64")]
    if len == 2 || addr & 3 != 0 {
        let half = |p, v| {
            AtomicU16::from_ptr(p as *mut u16).store(v, Release);
            flush(addr, len);
        };
        if len == 4 {
            // Every intermediate fetch must see a complete compressed trap.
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
    Word::from_ptr(addr as *mut _).store(data as _, SeqCst);
    flush(addr, len);
}

#[test]
fn decode_at_unreadable_boundary() {
    unsafe {
        let size = os::getpagesize() as usize;
        let ptr = os::map(2 * size, PROT_READ | PROT_WRITE);
        assert_ne!(ptr, MAP_FAILED);
        let end = ptr.add(size);
        assert_eq!(mprotect(end, size, 0), 0);
        // Each suffix needs more bytes on x86. On RISC-V, 0x83 starts a 32-bit instruction.
        end.sub(3).cast::<[u8; 3]>().write([0x48, 0x83, 0x48]);
        assert!(decode(end as usize).is_none());
        for k in 1..=3 {
            assert!(decode(end as usize - k).is_none());
        }

        // The second page is now readable but belongs to a different mapping.
        assert_eq!(mprotect(end, size, PROT_READ), 0);
        assert!(mapping(end as usize - 1).unwrap().1 > size);
        assert_eq!(os::munmap(ptr, 2 * size), 0);
    }
}
