// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::maps;
use os::{EIO, EOPNOTSUPP, PROT_EXEC, PROT_READ, PROT_WRITE};

#[cfg(test)]
use faults::mprotect;
#[cfg(not(test))]
use os::mprotect;
#[cfg(test)]
#[path = "../tests/unit/faults_test.rs"]
mod faults;

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Instruction {
    pub orig: u32,
    pub len: usize,
    pub emulate: bool,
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

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
fn slot(insn: Instruction) -> Result<MappedRegion, i32> {
    let page = MappedRegion::writable(8)?;
    let p = page.as_ptr();
    // Both words fit in the fresh page; the breakpoint need not be aligned.
    unsafe {
        p.cast::<u32>().write(insn.orig);
        p.add(insn.len).cast::<u32>().write_unaligned(arch::BREAK);
        flush(p as usize, 8);
        (mprotect(p.cast(), 8, PROT_READ | PROT_EXEC) == 0)
            .then_some(page)
            .ok_or(-EIO)
    }
}

// Displaced instructions can still be executing after detach. Only the code
// and its continuation survive forever. Publish the dispatch pointer once
// arming succeeds, so a failed first install never pins an empty target.
static CODE: AtomicPtr<Code> = AtomicPtr::new(null_mut());

pub(super) fn code_for(pc: usize) -> Option<&'static Code> {
    core::iter::successors(unsafe { CODE.load(Acquire).as_ref() }, |c| c.older).find(|c| {
        let slot = c.slot.as_ref();
        pc == c.addr || slot.is_some_and(|m| pc == m.as_ptr() as usize + c.insn.len)
    })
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
    dirty: core::cell::Cell<bool>,
}

impl Code {
    pub(crate) unsafe fn prepare(
        addr: usize,
        old: Option<&'static Self>,
    ) -> Result<&'static Self, i32> {
        // Repair a failed rollback before reading the instruction again.
        if let Some(code) = old {
            return_if!(code.armed.get(), Ok(code));
            if code.dirty.get() {
                unsafe { code.write(null_mut()) }?;
            }
        }
        let (insn, prot) = unsafe { decode(addr) }?;
        if let Some(code) = old.filter(|code| code.insn == insn) {
            return Ok(code);
        }
        let size = usize::try_from(os::getpagesize()).map_err(|_| -EIO)?;
        return_if!(size < 4, Err(-EIO));
        let code = retain(Self {
            older: unsafe { CODE.load(Acquire).as_ref() },
            calls: AtomicPtr::default(),
            addr,
            insn,
            slot: (!insn.emulate).then(|| slot(insn)).transpose()?,
            size,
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

    // Track actual instruction and permission state separately. A retry with
    // the right instruction already in place only repairs page permissions.
    pub(crate) unsafe fn write(&self, calls: *mut Dispatch) -> Result<(), i32> {
        let arm = !calls.is_null();
        // INT3 replaces only the first byte, even when decoding spans two pages.
        let split = (self.addr & (self.size - 1)) + self.insn.len > self.size;
        let pages = 1 + usize::from(!cfg!(target_arch = "x86_64") && split);
        let change = arm != self.armed.get();
        let writable = |&i: &usize| !change || self.set(i, PROT_WRITE);
        let n = (0..pages).take_while(writable).count();
        let mut failed = n != pages;
        if change && !failed {
            let data = if arm { arch::BREAK } else { self.insn.orig };
            unsafe { patch(self.addr, data, self.insn.len) };
            self.armed.set(arm);
        }
        // Restore the opened prefix in acquisition order. Report even a retried failure.
        for i in 0..n {
            if !self.set(i, 0) {
                failed = true;
                self.set(i, 0);
            }
        }
        self.dirty.set(failed);
        if !failed {
            self.calls.store(calls, Release);
        } else if arm && self.armed.get() {
            let _ = unsafe { self.write(null_mut()) };
        }
        (!failed).then_some(()).ok_or(-EIO)
    }
}

// Keep the permissions from the same scan that bounds the fetch. A split
// instruction can span distinct mappings, so read each byte independently.
pub unsafe fn decode(addr: usize) -> Result<(Instruction, [i32; 2]), i32> {
    let (prot, limit) = maps::readable(addr, 4, maps::reader()).ok_or(-EIO)?;
    let valid = addr != 0 && addr.is_multiple_of(arch::ALIGN);
    return_if!(!valid, Err(-EOPNOTSUPP));
    let byte = |i| unsafe { ((addr + i) as *const u8).read() };
    Ok((instruction(limit, byte).ok_or(-EOPNOTSUPP)?, prot))
}

pub(super) fn instruction(limit: usize, byte: impl Fn(usize) -> u8) -> Option<Instruction> {
    let mut word = core::array::from_fn(|i| if i < limit { byte(i) } else { 0 });
    let (len, emulate) = arch::decode(u32::from_ne_bytes(word))?;
    // The relocation slot stores one word. Never copy a partial instruction.
    word.get_mut(len..)?.fill(0);
    let orig = u32::from_ne_bytes(word);
    (len <= limit).then_some(Instruction { orig, len, emulate })
}

// RISC-V needs the Linux all-hart flush. Generic __clear_cache can be a no-op.
unsafe fn flush(_addr: usize, _len: usize) {
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        #[cfg(target_arch = "aarch64")]
        os::__clear_cache(_addr, _addr + _len);
        #[cfg(target_arch = "riscv64")]
        os::__riscv_flush_icache(_addr, _addr + _len, 0);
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
        let compressed = len == 2 && data == arch::BREAK;
        let low = if compressed { arch::COMPRESSED } else { data };
        return half(addr, low as u16);
    }
    unsafe {
        arch::Word::from_ptr(addr as *mut _).store(data as _, SeqCst);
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
        let (prot, readable) = maps::readable(end as usize - 1, 4, maps::reader()).unwrap();
        assert!(readable > size);
        assert_eq!(prot, [PROT_READ | PROT_WRITE, PROT_READ]);
    }
}
