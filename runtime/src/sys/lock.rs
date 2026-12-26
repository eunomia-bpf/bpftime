// SPDX-License-Identifier: MIT
//! Only the creator initializes zeroed, address-stable storage. Destruction
//! requires quiescence. pthread returns error codes directly.
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use core::{cell::UnsafeCell, marker::PhantomData};

include!(concat!(env!("OUT_DIR"), "/mutex.rs"));
#[repr(C)]
#[derive(Default)]
pub struct RawLock {
    mutex: UnsafeCell<Mutex>,
    state: AtomicU32, // 0 idle, 2 initializing, 1 ready
}
const _: () = assert!(size_of::<RawLock>() == size_of::<Mutex>() + 8 && align_of::<RawLock>() == 8);
// Only pthread accesses the opaque bytes after release publication.
unsafe impl Sync for RawLock {}
extern "C" {
    fn pthread_mutexattr_init(a: *mut u64) -> i32;
    fn pthread_mutexattr_setpshared(a: *mut u64, shared: i32) -> i32;
    fn pthread_mutexattr_destroy(a: *mut u64) -> i32;
    fn pthread_mutex_init(m: *mut Mutex, a: *const u64) -> i32;
    fn pthread_mutex_destroy(m: *mut Mutex) -> i32;
    fn pthread_mutex_trylock(m: *mut Mutex) -> i32;
    fn pthread_mutex_unlock(m: *mut Mutex) -> i32;
    #[cfg(target_os = "linux")]
    fn pthread_mutexattr_setrobust(a: *mut u64, robust: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn pthread_mutex_consistent(m: *mut Mutex) -> i32;
}

impl RawLock {
    pub fn ready(&self) -> bool {
        self.state.load(Acquire) == 1
    }
    pub unsafe fn init(&self) -> bool {
        if let Err(state) = self.state.compare_exchange(0, 2, Acquire, Acquire) {
            return state == 1;
        }
        // pthread_mutexattr_t fits 16 bytes on Darwin, 8 on Linux.
        let mut attr = [0u64; 2];
        let a = attr.as_mut_ptr();
        let mut ok = unsafe { pthread_mutexattr_init(a) } == 0;
        if ok {
            ok = unsafe { pthread_mutexattr_setpshared(a, 1) } == 0; // PROCESS_SHARED
            #[cfg(target_os = "linux")]
            if ok {
                ok = unsafe { pthread_mutexattr_setrobust(a, 1) } == 0; // ROBUST
            }
            ok = ok && unsafe { pthread_mutex_init(self.mutex.get(), a) } == 0;
            unsafe { pthread_mutexattr_destroy(a) };
        }
        self.state.store(ok as u32, Release);
        ok
    }
    pub unsafe fn destroy(&self) {
        if self.ready() && unsafe { pthread_mutex_destroy(self.mutex.get()) } == 0 {
            self.state.store(0, Release);
        }
    }
    pub fn take(&self) -> Option<ShmLockGuard<'_>> {
        return_if!(!self.ready(), None);
        let m = self.mutex.get();
        let rc = unsafe { pthread_mutex_trylock(m) };
        #[cfg(target_os = "linux")]
        if rc == 130 {
            // EOWNERDEAD transfers ownership. Drop the guard if recovery fails.
            let guard = ShmLockGuard(self, PhantomData);
            return (unsafe { pthread_mutex_consistent(m) } == 0).then_some(guard);
        }
        (rc == 0).then(|| ShmLockGuard(self, PhantomData))
    }
    pub unsafe fn release(&self) {
        unsafe { pthread_mutex_unlock(self.mutex.get()) };
    }
}
// Only the acquiring thread can drop this ownership token.
pub struct ShmLockGuard<'a>(&'a RawLock, PhantomData<*mut ()>);
impl Drop for ShmLockGuard<'_> {
    fn drop(&mut self) {
        unsafe { self.0.release() }
    }
}

// FUTEX_WAIT_PRIVATE (128) and FUTEX_WAKE_PRIVATE (129) bypass the preloaded
// syscall symbol. Darwin's ULF_NO_ERRNO also preserves the caller's errno.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn __ulock_wait(op: u32, addr: *const AtomicU32, value: u64, timeout: u32) -> i32;
    fn __ulock_wake(op: u32, addr: *const AtomicU32, value: u64) -> i32;
}

// Recheck after EINTR, EAGAIN and spurious wakeups. Keep the word borrowed
// through the kernel call and compare the same low 32 bits on both systems.
pub fn wait_while(word: &AtomicU32, busy: u32) -> u32 {
    loop {
        let value = word.load(Acquire);
        return_if!(value != busy, value);
        let addr = core::ptr::from_ref(word);
        #[cfg(target_os = "linux")]
        let _ = unsafe { bpftime_attach_common::linux!(202, 98, addr, 128, busy, 0, 0, 0) };
        #[cfg(target_os = "macos")]
        let _ = unsafe { __ulock_wait(0x01000001, addr, busy as u64, 0) };
    }
}
pub fn wake(word: &AtomicU32, all: bool) {
    let addr = core::ptr::from_ref(word);
    #[cfg(target_os = "linux")]
    let count = if all { i32::MAX } else { 1 };
    #[cfg(target_os = "linux")]
    let _ = unsafe { bpftime_attach_common::linux!(202, 98, addr, 129, count, 0, 0, 0) };
    #[cfg(target_os = "macos")]
    let _ = unsafe { __ulock_wake(if all { 0x01000101 } else { 0x01000001 }, addr, 0) };
}

// The high bit carries contention across handoff. Even if a fresh
// caller acquired first, each slow-path owner wakes another sleeper.
const WAITERS: u32 = 1u32 << 31;
pub struct WordGuard<'a>(&'a AtomicU32);
impl Drop for WordGuard<'_> {
    fn drop(&mut self) {
        return_if!(self.0.swap(0, Release) & WAITERS == 0);
        wake(self.0, false);
    }
}
/// Use the same positive tag for all callers. A PID lets exactly one
/// child thread replace an owner inherited across fork.
pub fn lock(word: &AtomicU32, owner: u32) -> WordGuard<'_> {
    debug_assert!((1..WAITERS).contains(&owner));
    if word.compare_exchange(0, owner, Acquire, Relaxed).is_err() {
        let busy = owner | WAITERS;
        while word.swap(busy, Acquire) & !WAITERS == owner {
            wait_while(word, busy);
        }
    }
    WordGuard(word)
}

// A nested writer skips the batch. Acquire a concurrent shutdown request
// on release so the active poller can finish teardown if it lost the race.
pub fn try_with<T: Default>(busy: &AtomicBool, f: impl FnOnce() -> T) -> T {
    return_if!(busy.swap(true, Acquire), T::default());
    let result = f();
    busy.swap(false, AcqRel);
    result
}

// Only the winner runs setup. A failed attempt allows a later call to retry,
// but callers already waiting for it must observe the published result.
pub fn init_once(
    state: &AtomicU32,
    recursive: impl FnOnce() -> bool,
    setup: impl FnOnce() -> bool,
) -> bool {
    // A child can take over an incomplete setup inherited across fork.
    let current = state.load(Acquire);
    return_if!(matches!(current, 1 | 2), current == 2);
    let busy = (-super::os::getpid()).cast_unsigned();
    let claim = || state.compare_exchange(current, busy, AcqRel, Acquire);
    if current == busy || claim().is_err() {
        // A recursive call from setup cannot wait on itself.
        return !recursive() && wait_while(state, busy) == 2;
    }
    let result = if setup() { 2 } else { 0 };
    let published = state.compare_exchange(busy, result, Release, Relaxed);
    wake(state, true);
    result == 2 && published.is_ok()
}

/// Caller-synchronized static `.bss` storage.
pub struct Bss<T>(pub UnsafeCell<T>);
unsafe impl<T> Sync for Bss<T> {}
impl<T> Bss<T> {
    pub const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }
}
