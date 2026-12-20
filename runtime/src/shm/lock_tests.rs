// SPDX-License-Identifier: MIT
use super::lock::ShmLock;
use crate::ffi::*;
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

#[test]
fn bounded_reentry_and_slot_exhaustion() {
    let slots = [ShmLock::default(), ShmLock::default()];
    let p = slots.as_ptr();
    // Stable storage until the last lease is returned.
    unsafe {
        for m in &slots {
            assert!(!bpftime_shm_lock_is_ready(m));
            assert!(bpftime_shm_lock_init(m));
        }
        let before = bpftime_shm_lock_trylock_skips();
        let guard = slots[1].try_lock_bounded(0);
        assert!(guard.is_some());
        assert!(bpftime_shm_lock_init(&slots[1]));
        assert_eq!(slots[1].with_lock(false, false, || 7), 7);
        assert_eq!(slots[1].with_lock(true, false, || 7), -crate::sys::EBUSY);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 3), 0);
        bpftime_shm_lock_release_slot(p, 2, -1);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 1), -1);
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, 2);
        drop(guard);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 3), 1);
        for i in 0..2 {
            bpftime_shm_lock_release_slot(p, 2, i);
            let m = &slots[i as usize];
            assert!(m.try_lock_bounded(1).is_some());
            bpftime_shm_lock_destroy(m);
            assert!(!m.ready());
        }
    }
}

#[test]
fn serialized_updates() {
    extern crate std;
    let lock = ShmLock::default();
    let count = AtomicU32::new(0);
    assert!(unsafe { lock.init() });
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..1000 {
                    assert_eq!(
                        lock.with_lock(true, true, || {
                            count.store(count.load(Relaxed) + 1, Relaxed);
                            0
                        }),
                        0
                    );
                }
            });
        }
    });
    assert_eq!(count.load(Relaxed), 4000);
    unsafe { lock.destroy() }
}

#[test]
fn blocking_timeout_and_reacquire() {
    extern crate std;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let lock = ShmLock::default();
    assert!(unsafe { lock.init() });
    std::thread::scope(|scope| {
        let before = bpftime_shm_lock_trylock_skips();
        let held = lock.acquire(true);
        assert!(held.is_ok());
        let (tx, rx) = mpsc::channel();
        let lock = &lock;
        scope.spawn(move || {
            let start = Instant::now();
            let missed = lock.acquire(true).is_err();
            let _ = tx.send((missed, start.elapsed()));
        });
        // Release even if a regression leaves the waiter blocked.
        let result = rx.recv_timeout(Duration::from_secs(2));
        drop(held);
        assert!(bpftime_shm_lock_trylock_skips() > before);
        assert!(matches!(result, Ok((true, elapsed)) if elapsed >= Duration::from_millis(90)));
    });
    assert!(lock.acquire(true).is_ok());
    unsafe { lock.destroy() }
}
