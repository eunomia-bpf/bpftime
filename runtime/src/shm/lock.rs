// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub use crate::sys::lock::{RawLock as ShmLock, ShmLockGuard};
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

const NONBLOCKING_TRYLOCK_ATTEMPTS: u32 = 16;
pub static SHM_TRYLOCK_SKIPS: AtomicU64 = AtomicU64::new(0);
pub fn skipped() {
    SHM_TRYLOCK_SKIPS.fetch_add(1, Relaxed);
}
impl ShmLock {
    pub fn try_lock_bounded(&self, attempts: u32) -> Option<ShmLockGuard<'_>> {
        for i in 0..attempts.max(1) {
            if i != 0 {
                // Space out helper retries without stretching the 128-try perf path.
                // 32 + 64 + 13 * 128 = 1760 pauses at most.
                let spins = if attempts == NONBLOCKING_TRYLOCK_ATTEMPTS {
                    32 << (i - 1).min(2)
                } else {
                    1
                };
                for _ in 0..spins {
                    core::hint::spin_loop();
                }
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
