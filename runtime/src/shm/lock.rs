// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub use crate::sys::lock::{RawLock as ShmLock, ShmLockGuard};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

pub const DEFAULT_TRYLOCK_ATTEMPTS: u8 = 16;
static SHM_TRYLOCK_SKIPS: AtomicU64 = AtomicU64::new(0);
pub fn skipped() {
    SHM_TRYLOCK_SKIPS.fetch_add(1, Relaxed);
}
pub fn bpftime_shm_lock_try_acquire(m: &ShmLock) -> bool {
    m.take().map(core::mem::forget).is_some()
}
pub fn bpftime_shm_lock_trylock_skips() -> u64 {
    SHM_TRYLOCK_SKIPS.load(Relaxed)
}
impl ShmLock {
    // Skip unavailable slots without a lock operation. The lease protects
    // the payload only if the predicate still holds after acquisition.
    pub fn take_if(&self, available: impl Fn() -> bool) -> Option<ShmLockGuard<'_>> {
        return_if!(!available(), None);
        self.take().filter(|_| available())
    }
    pub fn acquire(&self) -> Result<ShmLockGuard<'_>, i32> {
        self.acquire_with_retries(DEFAULT_TRYLOCK_ATTEMPTS)
    }
    pub fn acquire_with_retries(&self, attempts: u8) -> Result<ShmLockGuard<'_>, i32> {
        self.retry(attempts.max(1), None)
    }
    pub fn acquire_stripe(&self, generation: &AtomicU32) -> Result<ShmLockGuard<'_>, i32> {
        self.retry(DEFAULT_TRYLOCK_ATTEMPTS, Some(generation))
    }
    // Only changing buckets get another batch. A stopped or reentrant
    // owner exhausts one batch of immediate attempts.
    #[inline]
    fn retry(&self, attempts: u8, stripe: Option<&AtomicU32>) -> Result<ShmLockGuard<'_>, i32> {
        let generation = || stripe.map(|g| g.load(Relaxed));
        for _ in 0..DEFAULT_TRYLOCK_ATTEMPTS {
            let before = generation();
            for i in 0..attempts {
                let delay = if stripe.is_some() { i * 3 } else { i.min(1) };
                for _ in 0..delay {
                    core::hint::spin_loop();
                }
                if let Some(guard) = self.take() {
                    return Ok(guard);
                }
                if stripe.is_none() && !self.ready() {
                    break;
                }
            }
            if generation() == before {
                break;
            }
        }
        skipped();
        Err(-crate::sys::EBUSY as i32)
    }
    #[cfg(test)]
    pub fn with_lock(&self, should_lock: bool, f: impl FnOnce() -> i64) -> i64 {
        return_if!(!should_lock, f());
        self.acquire().map_or_else(i64::from, |_guard| f())
    }
}
// Prefer the current CPU, then wrap once. Charge only a fully missed scan.
pub fn try_lease_slot(slots: &[ShmLock], preferred: i32) -> i32 {
    let start = some_or_return!((preferred.max(0) as usize).checked_rem(slots.len()), -1);
    let mut scan = (start..slots.len()).chain(0..start);
    let slot = scan.find(|&i| matches!(slots.get(i), Some(s) if bpftime_shm_lock_try_acquire(s)));
    if slot.is_none() {
        skipped();
    }
    slot.map_or(-1, |i| i as i32)
}
