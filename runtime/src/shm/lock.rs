// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub use crate::sys::lock::{RawLock as ShmLock, ShmLockGuard};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

const NONBLOCKING_TRYLOCK_ATTEMPTS: u32 = 16;
pub static SHM_TRYLOCK_SKIPS: AtomicU64 = AtomicU64::new(0);
pub fn skipped() {
    SHM_TRYLOCK_SKIPS.fetch_add(1, Relaxed);
}
impl ShmLock {
    // Retry a contended stripe only while the bucket is changing. A stopped
    // or reentrant owner exhausts a single batch of immediate attempts.
    pub fn acquire_stripe(
        &self,
        blocking: bool,
        generation: &AtomicU32,
    ) -> Result<ShmLockGuard<'_>, i32> {
        if blocking {
            return self.acquire(true);
        }
        for _ in 0..NONBLOCKING_TRYLOCK_ATTEMPTS {
            let before = generation.load(Relaxed);
            for i in 0..NONBLOCKING_TRYLOCK_ATTEMPTS {
                for _ in 0..i * 3 {
                    core::hint::spin_loop();
                }
                if let Some(g) = self.take(false) {
                    return Ok(g);
                }
            }
            if generation.load(Relaxed) == before {
                break;
            }
        }
        skipped();
        Err(-crate::sys::EBUSY as i32)
    }
    pub fn try_lock_bounded(&self, attempts: u32) -> Option<ShmLockGuard<'_>> {
        for i in 0..attempts.max(1) {
            if i != 0 {
                core::hint::spin_loop();
            }
            if let Some(g) = self.take(false) {
                return Some(g);
            }
            if !self.ready() {
                break;
            }
        }
        skipped();
        None
    }
    pub fn acquire(&self, blocking: bool) -> Result<ShmLockGuard<'_>, i32> {
        if blocking {
            self.take(true).ok_or_else(|| {
                skipped();
                -1
            })
        } else {
            self.try_lock_bounded(NONBLOCKING_TRYLOCK_ATTEMPTS)
                .ok_or(-crate::sys::EBUSY as i32)
        }
    }
    pub fn with_lock(&self, should_lock: bool, blocking: bool, f: impl FnOnce() -> i64) -> i64 {
        if !should_lock {
            return f();
        }
        match self.acquire(blocking) {
            Ok(_guard) => f(),
            Err(rc) => rc.into(),
        }
    }
}
// Prefer the current CPU, then wrap once. Charge only a fully missed scan.
pub fn try_lease_slot(slots: &[ShmLock], preferred: i32) -> i32 {
    let Some(start) = (preferred.max(0) as usize).checked_rem(slots.len()) else {
        return -1;
    };
    for i in (start..slots.len()).chain(0..start) {
        if let Some(g) = slots.get(i).and_then(|m| m.take(false)) {
            core::mem::forget(g);
            return i as i32;
        }
    }
    skipped();
    -1
}
pub fn release_slot(slots: &[ShmLock], slot: i32, release: impl FnOnce(&ShmLock)) {
    if let Some(m) = slots.get(slot as usize) {
        release(m);
    }
}
