// SPDX-License-Identifier: MIT
use super::*;
use libc::{
    mmap, mprotect, MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_EXEC, PROT_READ, PROT_WRITE,
};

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

impl Page {
    unsafe fn capture(base: usize, size: usize) -> Result<Self, i32> {
        let maps = libc::fopen(c"/proc/self/maps".as_ptr(), c"re".as_ptr());
        if maps.is_null() {
            return Err(-libc::EIO);
        }
        let mut line = [0; 512];
        let mut result = Err(-libc::EIO);
        while !libc::fgets(line.as_mut_ptr(), 512, maps).is_null() {
            let (mut lo, mut hi) = (0usize, 0usize);
            let mut flags = [0u8; 5];
            if libc::sscanf(
                line.as_ptr(),
                c"%lx-%lx %4s".as_ptr(),
                &mut lo,
                &mut hi,
                flags.as_mut_ptr(),
            ) == 3
                && (lo..hi).contains(&base)
            {
                let prot = (i32::from(flags[0] == b'r') * PROT_READ)
                    | (i32::from(flags[1] == b'w') * PROT_WRITE)
                    | (i32::from(flags[2] == b'x') * PROT_EXEC);
                result = Ok(Page { base, size, prot });
                break;
            }
        }
        libc::fclose(maps);
        result
    }
    fn set(&self, extra: i32) -> bool {
        unsafe { mprotect(self.base as *mut _, self.size, self.prot | extra) == 0 }
    }
}

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
pub unsafe fn slot(insn: Option<Instruction>) -> Result<usize, i32> {
    let size = libc::sysconf(libc::_SC_PAGESIZE) as usize;
    let p = mmap(
        null_mut(),
        size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0,
    );
    if p == MAP_FAILED {
        return Err(-libc::ENOMEM);
    }
    let n = if let Some(i) = insn {
        p.cast::<u32>().write(i.orig);
        i.len
    } else {
        0
    };
    p.add(n).cast::<u32>().write_unaligned(arch::BREAK);
    arch::flush(p as usize, n + 4);
    if mprotect(p, size, PROT_READ | PROT_EXEC) != 0 {
        libc::munmap(p, size);
        return Err(-libc::EIO);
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
        let size = libc::sysconf(libc::_SC_PAGESIZE);
        if size <= 0 {
            return Err(-libc::EIO);
        }
        let size = size as usize;
        let base = addr & !(size - 1);
        let mut pages = [Page::capture(base, size)?, Page::default()];
        let insn = arch::decode(addr).ok_or(-libc::ENOTSUP)?;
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
                    return Err(-libc::EIO);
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
            arch::patch(self.addr, if arm { i.trap } else { i.orig }, i.len);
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
            Err(-libc::EIO)
        } else {
            Ok(())
        }
    }
}
