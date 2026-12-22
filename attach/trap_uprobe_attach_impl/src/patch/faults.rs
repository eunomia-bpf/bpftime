// SPDX-License-Identifier: MIT
use super::*;
use probes::{arm, count, detach};
use std::cell::Cell;

#[derive(Clone, Copy)]
enum Fault {
    None,
    Write,
    Rwx,
    RestoreOnce,
    RestoreAlways,
    Rollback,
}

std::thread_local! {
    static WATCH: Cell<(usize, usize, Fault)> = const { Cell::new((0, 0, Fault::None)) };
}

pub(super) unsafe fn mprotect(p: Ptr, len: usize, prot: i32) -> i32 {
    let (start, end, fault) = WATCH.get();
    if (start..end).contains(&(p as usize)) {
        let write = prot & PROT_WRITE != 0;
        match fault {
            Fault::Write if write => return -1,
            Fault::Rwx if write && prot & PROT_EXEC != 0 => return -1,
            Fault::RestoreAlways if !write => return -1,
            Fault::RestoreOnce | Fault::Rollback if !write => {
                let next = if matches!(fault, Fault::Rollback) {
                    Fault::Write
                } else {
                    Fault::None
                };
                WATCH.set((start, end, next));
                return -1;
            }
            _ => {}
        }
    }
    os::mprotect(p, len, prot)
}

#[cfg(target_arch = "x86_64")]
const ORIGINAL: &[u8] = &[0x48, 0x89, 0xf8, 0x48, 0xff, 0xc0, 0xc3];
#[cfg(target_arch = "aarch64")]
const ORIGINAL: &[u8] = &[0, 4, 0, 0x91, 0xc0, 3, 0x5f, 0xd6];
#[cfg(target_arch = "riscv64")]
const ORIGINAL: &[u8] = &[0x13, 5, 0x15, 0, 0x67, 0x80, 0, 0];
const RX: i32 = PROT_READ | PROT_EXEC;
const RWX: i32 = RX | PROT_WRITE;

// Decoded sites survive detach, so keep each target mapped for the process lifetime.
fn target(cross: bool) -> usize {
    unsafe {
        let page = os::getpagesize() as usize;
        let p = mmap(null_mut(), 3 * page, 0, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert_ne!(p, MAP_FAILED);
        // Keep the RX page distinct from any preceding read-only mapping.
        let p = p.add(page);
        assert_eq!(os::mprotect(p, 2 * page, PROT_READ | PROT_WRITE), 0);
        let addr = p as usize + if cross { page - 2 } else { 0 };
        core::ptr::copy_nonoverlapping(ORIGINAL.as_ptr(), addr as *mut u8, ORIGINAL.len());
        flush(addr, ORIGINAL.len());
        assert_eq!(os::mprotect(p, 2 * page, RX), 0);
        if cross {
            assert_eq!(os::mprotect(p.add(page), page, RWX), 0);
        }
        WATCH.set((p as usize, p as usize + 2 * page, Fault::None));
        addr
    }
}

fn deny(fault: Fault) {
    let (lo, hi, _) = WATCH.get();
    WATCH.set((lo, hi, fault));
}

fn check(addr: usize, hits: u64) {
    let call: extern "C" fn(u64) -> u64 = unsafe { core::mem::transmute(addr) };
    assert_eq!(call(41), 42);
    assert_eq!(probes::HITS.load(Relaxed), hits);
}

fn restored(addr: usize, prot: i32) {
    assert_eq!(
        unsafe { core::slice::from_raw_parts(addr as *const u8, ORIGINAL.len()) },
        ORIGINAL
    );
    assert_eq!(unsafe { mapping(addr) }.unwrap().0, prot);
}

#[test]
fn failed_arm_and_rollback() {
    let _guard = REGISTRY.lock().unwrap();
    probes::HITS.store(0, Relaxed);
    for fault in [
        Fault::RestoreOnce,
        Fault::Rwx,
        Fault::RestoreAlways,
        Fault::Rollback,
    ] {
        let addr = target(false);
        deny(fault);
        assert_eq!(
            unsafe { bpftime_trap_attach(addr, ENTRY, addr, ENTRY, count as Ptr) },
            -os::EIO
        );
        check(addr, 0);
        match fault {
            Fault::Rollback => {}
            Fault::RestoreAlways => restored(addr, RWX),
            _ => restored(addr, RX),
        }
        deny(Fault::None);
        arm(addr, ENTRY, count);
        assert_eq!(unsafe { mapping(addr) }.unwrap().0, RX);
        check(addr, 1);
        detach(addr, ENTRY);
        restored(addr, RX);
        probes::HITS.store(0, Relaxed);
    }
}

#[test]
fn failed_disarm() {
    let _guard = REGISTRY.lock().unwrap();
    probes::HITS.store(0, Relaxed);
    let addr = target(false);
    arm(addr, ENTRY, count);
    for (fault, expected) in [(Fault::Write, false), (Fault::RestoreOnce, true)] {
        deny(fault);
        let mut removed = false;
        assert_eq!(
            unsafe { bpftime_trap_detach(addr, addr, ENTRY, &mut removed) },
            -os::EIO
        );
        assert_eq!(removed, expected);
        check(addr, 1);
    }
    restored(addr, RX);
}

#[cfg(not(target_arch = "aarch64"))]
#[test]
fn cross_page_permissions() {
    let _guard = REGISTRY.lock().unwrap();
    probes::HITS.store(0, Relaxed);
    let addr = target(true);
    arm(addr, ENTRY, count);
    check(addr, 1);
    detach(addr, ENTRY);
    restored(addr, RX);
    assert_eq!(unsafe { mapping(addr + 2) }.unwrap().0, RWX);
}
