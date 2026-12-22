// SPDX-License-Identifier: MIT
use super::*;
use os::{mmap, MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_EXEC, PROT_READ, PROT_WRITE};

#[cfg(test)]
use faults::mprotect;
#[cfg(not(test))]
use os::mprotect;
#[cfg(test)]
mod faults;

#[derive(Clone, Copy)]
pub struct Instruction {
    pub orig: u32,
    pub len: usize,
    pub trap: u32,
    pub emulate: bool,
}

#[derive(Default, Clone, Copy)]
struct Page {
    base: usize,
    size: usize,
    prot: i32,
}

// Return the original permissions and the number of contiguous readable
// bytes from addr. Adjacent mappings can have different write/execute bits.
unsafe fn mapping(addr: usize) -> Option<(i32, usize)> {
    let maps = os::fopen(c"/proc/self/maps".as_ptr(), c"re".as_ptr());
    if maps.is_null() {
        return None;
    }
    let result = read_mapping(addr, maps);
    os::fclose(maps);
    result
}

unsafe fn read_mapping(addr: usize, maps: *mut c_void) -> Option<(i32, usize)> {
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
        if os::sscanf(
            line.as_ptr(),
            c"%lx-%lx %4s".as_ptr(),
            &mut lo,
            &mut hi,
            flags.as_mut_ptr(),
        ) != 3
            || hi <= addr
        {
            continue;
        }
        if lo > end {
            break;
        }
        if prot.is_none() {
            prot = Some(
                (i32::from(flags[0] == b'r') * PROT_READ)
                    | (i32::from(flags[1] == b'w') * PROT_WRITE)
                    | (i32::from(flags[2] == b'x') * PROT_EXEC),
            );
        }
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
        fn fmemopen(buf: *mut c_void, size: usize, mode: *const core::ffi::c_char) -> *mut c_void;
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

impl Page {
    unsafe fn capture(base: usize, size: usize) -> Result<Self, i32> {
        let (prot, _) = mapping(base).ok_or(-os::EIO)?;
        Ok(Page { base, size, prot })
    }
    fn set(&self, extra: i32) -> bool {
        unsafe { mprotect(self.base as *mut _, self.size, self.prot | extra) == 0 }
    }
}

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
pub unsafe fn slot(insn: Option<Instruction>) -> Result<usize, i32> {
    let size = os::getpagesize() as usize;
    let p = mmap(
        null_mut(),
        size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0,
    );
    if p == MAP_FAILED {
        return Err(-os::ENOMEM);
    }
    let n = if let Some(i) = insn {
        p.cast::<u32>().write(i.orig);
        i.len
    } else {
        0
    };
    p.add(n).cast::<u32>().write_unaligned(arch::BREAK);
    flush(p as usize, n + 4);
    if mprotect(p, size, PROT_READ | PROT_EXEC) != 0 {
        os::munmap(p, size);
        return Err(-os::EIO);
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
        let size = os::getpagesize();
        if size <= 0 {
            return Err(-os::EIO);
        }
        let size = size as usize;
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
    pub fn repair(&self) -> Result<(), i32> {
        if self.dirty.load(Relaxed) {
            for p in self.pages.iter().filter(|p| p.size != 0) {
                if !p.set(0) {
                    return Err(-os::EIO);
                }
            }
            self.dirty.store(false, Relaxed);
        }
        Ok(())
    }
    // Track actual instruction and permission state separately. Even a
    // successful retry must propagate the original restoration error.
    pub unsafe fn write(&self, arm: bool) -> Result<(), i32> {
        let mut writable = 0;
        let mut failed = false;
        for p in self.pages.iter().filter(|p| p.size != 0) {
            if !p.set(PROT_WRITE) {
                failed = true;
                break;
            }
            writable += 1;
        }
        if !failed {
            let i = self.insn;
            patch(self.addr, if arm { i.trap } else { i.orig }, i.len);
            self.armed.store(arm, Relaxed);
        }
        for p in self.pages.iter().take(writable) {
            if !p.set(0) {
                failed = true;
                p.set(0);
            }
        }
        self.dirty.store(failed, Relaxed);
        if failed {
            Err(-os::EIO)
        } else {
            Ok(())
        }
    }
}

// Fetch only the bytes required by the instruction, including at a page end.
pub unsafe fn decode(addr: usize) -> Option<Instruction> {
    let (_, limit) = mapping(addr)?;
    if limit == 0 {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        arch::decode(|offset| {
            if offset >= limit {
                return None;
            }
            Some((addr as *const u8).add(offset).read())
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        (addr & 3 == 0 && limit >= 4)
            .then(|| (addr as *const u32).read())
            .and_then(arch::decode)
    }
    #[cfg(target_arch = "riscv64")]
    {
        if addr & 1 != 0 || limit < 2 {
            return None;
        }
        let half = (addr as *const u16).read() as u32;
        arch::decode(if half & 3 == 3 {
            if limit < 4 {
                return None;
            }
            (addr as *const u32).read_unaligned()
        } else {
            half
        })
    }
}
#[cfg(target_arch = "x86_64")]
unsafe fn patch(addr: usize, data: u32, _: usize) {
    AtomicU8::from_ptr(addr as *mut u8).store(data as u8, SeqCst);
}
#[cfg(target_arch = "x86_64")]
fn flush(_: usize, _: usize) {}

#[cfg(target_arch = "aarch64")]
unsafe fn flush(addr: usize, len: usize) {
    extern "C" {
        fn __clear_cache(begin: usize, end: usize);
    }
    __clear_cache(addr, addr + len);
}
#[cfg(target_arch = "aarch64")]
unsafe fn patch(addr: usize, data: u32, len: usize) {
    AtomicU32::from_ptr(addr as *mut u32).store(data, SeqCst);
    flush(addr, len);
}
#[cfg(target_arch = "riscv64")]
unsafe fn flush(addr: usize, len: usize) {
    extern "C" {
        fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    }
    __riscv_flush_icache(addr, addr + len, 0);
}

#[cfg(target_arch = "riscv64")]
unsafe fn patch(addr: usize, data: u32, len: usize) {
    let half = |p, v| {
        AtomicU16::from_ptr(p as *mut u16).store(v, Release);
        flush(addr, len);
    };
    if len == 2 {
        half(addr, data as u16);
    } else if addr & 3 == 0 {
        AtomicU32::from_ptr(addr as *mut u32).store(data, SeqCst);
        flush(addr, len);
    } else {
        // Every intermediate fetch must see a complete compressed trap.
        SPLITS.fetch_add(1, Relaxed);
        half(addr, arch::COMPRESSED as u16);
        half(addr + 2, (data >> 16) as u16);
        half(addr, data as u16);
    }
}

#[test]
fn decode_at_unreadable_boundary() {
    unsafe {
        let size = os::getpagesize() as usize;
        let ptr = mmap(
            null_mut(),
            2 * size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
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
