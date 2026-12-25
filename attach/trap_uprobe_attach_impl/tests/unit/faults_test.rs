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
        let next = match (fault, prot & PROT_WRITE != 0) {
            (Fault::Write, true) | (Fault::RestoreAlways, false) => return -1,
            (Fault::Rwx, true) if prot & PROT_EXEC != 0 => return -1,
            (Fault::RestoreOnce, false) => Some(Fault::None),
            (Fault::Rollback, false) => Some(Fault::Write),
            _ => None,
        };
        if let Some(next) = next {
            WATCH.set((start, end, next));
            return -1;
        }
    }
    unsafe { bpftime_attach_common::linux::mprotect(p, len, prot) }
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
        let page = getpagesize() as usize;
        let base = MappedRegion::map(0, 3 * page, 0, 0x22, -1).unwrap().leak();
        // Keep the RX page distinct from any preceding read-only mapping.
        let p = (base + page) as Ptr;
        assert_eq!(
            bpftime_attach_common::linux::mprotect(p, 2 * page, PROT_READ | PROT_WRITE),
            0
        );
        let addr = p as usize + if cross { page - 2 } else { 0 };
        core::ptr::copy_nonoverlapping(ORIGINAL.as_ptr(), addr as *mut u8, ORIGINAL.len());
        // SAFETY: `[addr, addr + ORIGINAL.len())` lies inside the fresh test mapping.
        flush_icache(addr, ORIGINAL.len());
        assert_eq!(bpftime_attach_common::linux::mprotect(p, 2 * page, RX), 0);
        if cross {
            assert_eq!(
                bpftime_attach_common::linux::mprotect(p.add(page), page, RWX),
                0
            );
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
    assert_eq!((call(41), probes::HITS.load(Relaxed)), (42, hits));
}

fn prot(addr: usize) -> i32 {
    maps::readable(addr, 1, maps::reader()).unwrap().0[0]
}

fn restored(addr: usize, expected: i32) {
    let bytes = unsafe { core::slice::from_raw_parts(addr as *const u8, ORIGINAL.len()) };
    assert_eq!(bytes, ORIGINAL);
    assert_eq!(prot(addr), expected);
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
        assert_eq!(probes::try_attach(addr, ENTRY, count), -EIO);
        check(addr, 0);
        match fault {
            Fault::Rollback => {}
            Fault::RestoreAlways => restored(addr, RWX),
            _ => restored(addr, RX),
        }
        deny(Fault::None);
        let id = arm(addr, ENTRY, count);
        assert_eq!(prot(addr), RX);
        check(addr, 1);
        detach(id);
        restored(addr, RX);
        probes::HITS.store(0, Relaxed);
    }
}

#[test]
fn failed_disarm() {
    let _guard = REGISTRY.lock().unwrap();
    probes::HITS.store(0, Relaxed);
    let addr = target(false);
    let id = arm(addr, ENTRY, count);
    for (fault, expected) in [(Fault::Write, false), (Fault::RestoreOnce, true)] {
        deny(fault);
        assert_eq!(probes::remove(id), -EIO);
        assert_eq!(!code_for(addr).unwrap().armed.get(), expected);
        check(addr, 1);
    }
    deny(Fault::None);
    // The failed removal still owns its ID for retry, but the site is disarmed.
    assert!([ENTRY, RETURN]
        .into_iter()
        .all(|k| probes::try_attach(addr, k, count) == -EIO));
    detach(id);
    let ret = arm(addr, RETURN, count);
    check(addr, 2);
    detach(ret);
    restored(addr, RX);
}

#[cfg(not(target_arch = "aarch64"))]
#[test]
fn cross_page_permissions() {
    let _guard = REGISTRY.lock().unwrap();
    probes::HITS.store(0, Relaxed);
    let addr = target(true);
    #[cfg(target_arch = "x86_64")]
    WATCH.set((addr + 2, WATCH.get().1, Fault::Write));
    let id = arm(addr, ENTRY, count);
    check(addr, 1);
    detach(id);
    restored(addr, RX);
    assert_eq!(prot(addr + 2), RWX);
}
