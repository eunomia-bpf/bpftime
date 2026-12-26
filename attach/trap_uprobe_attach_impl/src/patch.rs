// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use arch::Instruction;
use bpftime_attach_common::maps;
use os::{EIO, EOPNOTSUPP, PROT_EXEC, PROT_READ, PROT_WRITE};

#[cfg(test)]
use faults::mprotect;
#[cfg(not(test))]
use os::mprotect;
#[cfg(test)]
#[path = "../tests/unit/faults_test.rs"]
mod faults;

// Displaced instructions can still be executing after detach.
static CODE: AtomicPtr<Code> = AtomicPtr::new(null_mut());

fn head() -> Option<&'static Code> {
    unsafe { CODE.load(Acquire).as_ref() }
}

pub(super) fn code_for(pc: usize) -> Option<&'static Code> {
    core::iter::successors(head(), |c| c.older).find(|c| {
        let slot = c.slot.as_ref();
        pc == c.addr || slot.is_some_and(|m| pc == m.as_ptr() as usize + c.insn.len)
    })
}

fn slot(insn: Instruction) -> Result<MappedRegion, i32> {
    let page = MappedRegion::writable(8)?;
    let p = page.as_ptr();
    unsafe {
        p.cast::<u32>().write(insn.orig);
        p.add(insn.len).cast::<u32>().write_unaligned(arch::BREAK);
        os::flush_icache(p as usize, 8);
        let ok = mprotect(p.cast(), 8, PROT_READ | PROT_EXEC) == 0;
        ok.then_some(page).ok_or(-EIO)
    }
}

pub(crate) struct Code {
    older: Option<&'static Code>,
    pub calls: AtomicPtr<Dispatch>,
    pub addr: usize,
    pub insn: Instruction,
    pub slot: Option<MappedRegion>,
    size: usize,
    prot: [i32; 2],
    pub armed: core::cell::Cell<bool>,
    pub dirty: core::cell::Cell<bool>,
}

impl Code {
    pub(crate) fn install(
        addr: usize,
        old: Option<&'static Self>,
        (insn, prot): (Instruction, [i32; 2]),
    ) -> Result<&'static Self, i32> {
        if let Some(code) = old.filter(|c| c.insn == insn) {
            return Ok(code);
        }
        let size = os::getpagesize();
        return_if!(size < 4, Err(-EIO));
        let code = retain(Self {
            older: head(),
            calls: AtomicPtr::default(),
            addr,
            insn,
            slot: (!insn.emulate).then(|| slot(insn)).transpose()?,
            size: size as usize,
            prot,
            armed: Default::default(),
            dirty: Default::default(),
        })?;
        CODE.store(from_ref(code).cast_mut(), Release);
        Ok(code)
    }

    fn set(&self, i: usize, extra: i32) -> bool {
        let page = ((self.addr & !(self.size - 1)) + i * self.size) as Ptr;
        unsafe { mprotect(page, self.size, self.prot[i] | extra) == 0 }
    }

    pub(crate) unsafe fn write(&self, calls: *mut Dispatch) -> Result<(), i32> {
        let want = !calls.is_null();
        let mut arm = want;
        let split = (self.addr & (self.size - 1)) + self.insn.len > self.size;
        let pages = 1 + usize::from(!cfg!(target_arch = "x86_64") && split);
        loop {
            let change = arm != self.armed.get();
            let w = |&i: &usize| !change || self.set(i, PROT_WRITE);
            let n = (0..pages).take_while(w).count();
            let mut failed = n != pages;
            if change && !failed {
                let (addr, len) = (self.addr, self.insn.len);
                let data = if arm { arch::BREAK } else { self.insn.orig };
                #[cfg(target_arch = "riscv64")]
                let c = len == 2 && data == arch::BREAK;
                #[cfg(target_arch = "riscv64")]
                let lo = if c { arch::COMPRESSED } else { data };
                #[cfg(all(test, target_arch = "riscv64"))]
                if len == 4 && addr & 3 != 0 {
                    SPLITS.fetch_add(1, Relaxed);
                }
                unsafe {
                    #[cfg(target_arch = "riscv64")]
                    if len == 2 || addr & 3 != 0 {
                        let seq = [(addr, arch::COMPRESSED), (addr + 2, data >> 16), (addr, lo)];
                        for &(q, v) in &seq[usize::from(len != 4) * 2..] {
                            AtomicU16::from_ptr(q as *mut u16).store(v as u16, Release);
                            os::flush_icache(addr, len);
                        }
                    }
                    if !cfg!(target_arch = "riscv64") || (len != 2 && addr & 3 == 0) {
                        arch::Word::from_ptr(addr as *mut _).store(data as _, SeqCst);
                        os::flush_icache(addr, len);
                    }
                }
                self.armed.set(arm);
            }
            for i in 0..n {
                if !self.set(i, 0) {
                    failed = true;
                    self.set(i, 0);
                }
            }
            self.dirty.set(failed);
            if !failed {
                let next = if arm { calls } else { null_mut() };
                self.calls.store(next, Release);
                return (arm == want).then_some(()).ok_or(-EIO);
            }
            return_if!(!arm || !self.armed.get(), Err(-EIO));
            arm = false;
        }
    }
}

pub unsafe fn decode(addr: usize) -> Result<(Instruction, [i32; 2]), i32> {
    let (prot, limit) = maps::readable(addr, 4, maps::reader()).ok_or(-EIO)?;
    let valid = addr != 0 && addr.is_multiple_of(arch::ALIGN);
    return_if!(!valid, Err(-EOPNOTSUPP));
    let byte = |i| unsafe { ((addr + i) as *const u8).read() };
    Ok((arch::instruction(limit, byte).ok_or(-EOPNOTSUPP)?, prot))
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
        maps::readable(0x1000, 4, |buf| bytes.read(buf).unwrap()),
        Some(([0, 0], 0))
    );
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
        assert!((0..=3).all(|k| decode(end as usize - k).is_err()));

        // The second page is now readable but belongs to a different mapping.
        assert_eq!(mprotect(end, size, PROT_READ), 0);
        let (prot, readable) = maps::readable(end as usize - 1, 4, maps::reader()).unwrap();
        assert!(readable > size);
        assert_eq!(prot, [PROT_READ | PROT_WRITE, PROT_READ]);
    }
}
