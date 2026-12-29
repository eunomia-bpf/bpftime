// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
pub use crate::sys::lock::{RawLock as ShmLock, ShmLockGuard};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

pub const DEFAULT_TRYLOCK_ATTEMPTS: u32 = 16;
pub const MAX_TRYLOCK_ATTEMPTS: u32 = 65_536;
pub const SYSCALL_TRYLOCK_ATTEMPTS: u32 = 65_536;
const fn call_attempts(from_syscall: bool) -> u32 {
    if from_syscall {
        SYSCALL_TRYLOCK_ATTEMPTS
    } else {
        DEFAULT_TRYLOCK_ATTEMPTS
    }
}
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
    pub fn acquire_with_retries(&self, attempts: u32) -> Result<ShmLockGuard<'_>, i32> {
        self.retry(attempts.clamp(1, MAX_TRYLOCK_ATTEMPTS), None)
    }
    pub fn acquire_for_call(&self, from_syscall: bool) -> Result<ShmLockGuard<'_>, i32> {
        self.acquire_with_retries(call_attempts(from_syscall))
    }
    pub fn acquire_stripe(
        &self,
        generation: &AtomicU32,
        from_syscall: bool,
    ) -> Result<ShmLockGuard<'_>, i32> {
        self.retry(call_attempts(from_syscall), Some(generation))
    }
    // Only changing buckets get another batch. The batch limit keeps the total
    // attempt count within MAX_TRYLOCK_ATTEMPTS; a stopped owner stops earlier.
    #[inline]
    fn retry(&self, attempts: u32, stripe: Option<&AtomicU32>) -> Result<ShmLockGuard<'_>, i32> {
        let generation = || stripe.map(|value| value.load(Relaxed));
        let batch_limit = (MAX_TRYLOCK_ATTEMPTS / attempts).min(DEFAULT_TRYLOCK_ATTEMPTS);
        for _ in 0..batch_limit {
            let before = generation();
            for attempt in 0..attempts {
                let delay = if stripe.is_some() && attempt < DEFAULT_TRYLOCK_ATTEMPTS {
                    attempt * 3
                } else {
                    attempt.min(1)
                };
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
    let slot = scan.find(|&i| slots.get(i).is_some_and(bpftime_shm_lock_try_acquire));
    if slot.is_none() {
        skipped();
    }
    slot.map_or(-1, |i| i as i32)
}
