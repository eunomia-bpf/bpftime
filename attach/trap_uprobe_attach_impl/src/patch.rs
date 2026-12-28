// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use arch::Instruction;
use bpftime_runtime::maps;
use os::{EIO, EOPNOTSUPP, PROT_EXEC, PROT_READ, PROT_WRITE};

#[cfg(test)]
use faults::mprotect;
#[cfg(not(test))]
use os::mprotect;
#[cfg(test)]
#[path = "../tests/unit/faults_test.rs"]
mod faults;

// Signal dispositions and continuation records outlive detach.
pub(crate) fn retain<T: 'static>(value: T) -> Result<&'static T, i32> {
    Ok(unsafe { bpftime_runtime::local(value)?.as_ref() })
}

// Displaced instructions can still be executing after detach. Only the code
// and its continuation survive forever. Publish the dispatch pointer once
// arming succeeds, so a failed first install never pins an empty target.
static CODE: AtomicPtr<Code> = AtomicPtr::new(null_mut());

fn head() -> Option<&'static Code> {
    unsafe { CODE.load(Acquire).as_ref() }
}

pub(super) fn code_for(pc: usize) -> Option<&'static Code> {
    core::iter::successors(head(), |code| code.older).find(|code| {
        let end = |reg: &MappedRegion| pc == reg.as_ptr() as usize + code.insn.len;
        pc == code.addr || code.slot.as_ref().is_some_and(end)
    })
}

// Slots hold position-independent bytes only. Finish each mapping before
// publishing it so no running instruction ever loses execute permission.
fn slot(insn: Instruction) -> Result<MappedRegion, i32> {
    // Both words fit in the fresh page; the breakpoint need not be aligned.
    let words = u64::from(insn.orig) | (u64::from(arch::BREAK) << (insn.len * 8));
    let (page, ()) = MappedRegion::init_anon(8, |buf| buf.copy_from_slice(&words.to_ne_bytes()))?;
    let ptr = page.as_ptr();
    // SAFETY: `ptr` points to the 8-byte mapped continuation page.
    unsafe { os::flush_icache(ptr as usize, 8) };
    let ok = unsafe { mprotect(ptr.cast(), 8, PROT_READ | PROT_EXEC) == 0 };
    ok.then_some(page).ok_or(-EIO)
}

pub(crate) struct Code {
    older: Option<&'static Code>,
    calls: AtomicPtr<Dispatch>,
    pub addr: usize,
    pub insn: Instruction,
    pub slot: Option<MappedRegion>,
    size: usize,
    prot: [i32; 2],
    pub armed: core::cell::Cell<bool>,
    dirty: core::cell::Cell<bool>,
}

impl Code {
    pub(crate) fn calls(&self) -> Option<&'static Dispatch> {
        // Successful trap targets are never reclaimed while a signal can arrive.
        unsafe { self.calls.load(Acquire).as_ref() }
    }

    pub(crate) fn prepare(addr: usize, old: Option<&'static Self>) -> Result<&'static Self, i32> {
        // Repair a failed rollback before reading the instruction again.
        if let Some(code) = old {
            return_if!(code.armed.get(), Ok(code));
            return_if!(code.dirty.get() && code.write(None) < 0, Err(-EIO));
        }
        let (insn, prot) = decode(addr)?;
        if let Some(code) = old.filter(|code| code.insn == insn) {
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

    // Track actual instruction and permission state separately. A retry with
    // the right instruction already in place only repairs page permissions.
    pub(crate) fn write(&self, calls: Option<&'static Dispatch>) -> i32 {
        let arm = calls.is_some();
        // INT3 replaces only the first byte, even when decoding spans two pages.
        let split = (self.addr & (self.size - 1)) + self.insn.len > self.size;
        let pages = 1 + usize::from(!cfg!(target_arch = "x86_64") && split);
        let change = arm != self.armed.get();
        let open_wr = |&idx: &usize| !change || self.set(idx, PROT_WRITE);
        let count = (0..pages).take_while(open_wr).count();
        let mut failed = count != pages;
        if change && !failed {
            let (addr, len) = (self.addr, self.insn.len);
            let data = if arm { arch::BREAK } else { self.insn.orig };
            #[cfg(target_arch = "riscv64")]
            if len == 2 || addr & 3 != 0 {
                // Every intermediate fetch must see a complete compressed trap.
                #[cfg(test)]
                if len == 4 {
                    SPLITS.fetch_add(1, Relaxed);
                }
                let c = len == 2 && data == arch::BREAK;
                let lo = if c { arch::COMPRESSED } else { data };
                let seq = [(addr, arch::COMPRESSED), (addr + 2, data >> 16), (addr, lo)];
                for &(half_addr, half_val) in &seq[usize::from(len != 4) * 2..] {
                    // SAFETY: `[addr, addr + len)` is the decoded mapped instruction range.
                    let cell = unsafe { AtomicU16::from_ptr(half_addr as *mut u16) };
                    cell.store(half_val as u16, Release);
                    unsafe { os::flush_icache(addr, len) };
                }
            }
            if !cfg!(target_arch = "riscv64") || (len != 2 && addr & 3 == 0) {
                // SAFETY: `[addr, addr + len)` is the decoded mapped instruction range.
                unsafe { arch::Word::from_ptr(addr as *mut _).store(data as _, SeqCst) };
                unsafe { os::flush_icache(addr, len) };
            }
            self.armed.set(arm);
        }
        // Restore the opened prefix in acquisition order. Report even a retried failure.
        for idx in 0..count {
            if !self.set(idx, 0) {
                failed = true;
                self.set(idx, 0);
            }
        }
        self.dirty.set(failed);
        if failed {
            let _ = (arm && self.armed.get()).then(|| self.write(None));
            return -EIO;
        }
        let ptr = calls.map_or(null_mut(), |cb| from_ref(cb).cast_mut());
        self.calls.store(ptr, Release);
        0
    }
}

// Keep the permissions from the same scan that bounds the fetch. A split
// instruction can span distinct mappings, so read each byte independently.
pub(crate) fn decode(addr: usize) -> Result<(Instruction, [i32; 2]), i32> {
    let (prot, limit) = maps::readable(addr, 4, maps::reader()).ok_or(-EIO)?;
    let bad = addr == 0 || !addr.is_multiple_of(arch::ALIGN);
    return_if!(bad, Err(-EOPNOTSUPP));
    let byte = |idx| unsafe { ((addr + idx) as *const u8).read() };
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
