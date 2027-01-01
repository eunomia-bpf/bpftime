// SPDX-License-Identifier: MIT
//! Only the creator initializes zeroed, address-stable storage. Destruction
//! requires quiescence. pthread returns error codes directly.
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use core::{cell::UnsafeCell, marker::PhantomData};

use super::abi::{self, Mutex, MutexAttr};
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
        let mut attr: MutexAttr = [0; abi::MUTEXATTR_WORDS];
        let a = attr.as_mut_ptr();
        let mut ok = unsafe { pthread_mutexattr_init(a) } == 0;
        if ok {
            ok = unsafe { pthread_mutexattr_setpshared(a, abi::PTHREAD_PROCESS_SHARED) } == 0;
            #[cfg(target_os = "linux")]
            if ok {
                ok = unsafe { pthread_mutexattr_setrobust(a, abi::PTHREAD_MUTEX_ROBUST) } == 0;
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
        if rc == abi::EOWNERDEAD {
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

fn wait_once(word: &AtomicU32, expected: u32) {
    let addr = core::ptr::from_ref(word);
    #[cfg(target_os = "linux")]
    let _ = unsafe {
        let (ts, op) = ([0i64, 1_000_000], abi::FUTEX_WAIT_PRIVATE);
        crate::sys!(SYS_FUTEX, addr, op, expected, ts.as_ptr())
    };
    #[cfg(target_os = "macos")]
    let _ = unsafe { __ulock_wait(0x01000001, addr, expected as u64, 1_000) };
}

// Bounded private futex/ulock wait: 1 ms slice × 2,000 slices ≈ 2 s cap.
// Rechecks after EINTR, EAGAIN and spurious wakeups without blocking forever.
pub fn wait_while(word: &AtomicU32, busy: u32) -> u32 {
    for _ in 0..2_000 {
        let value = word.load(Acquire);
        return_if!(value != busy, value);
        wait_once(word, busy);
    }
    word.load(Acquire)
}
pub fn wake(word: &AtomicU32, all: bool) {
    let addr = core::ptr::from_ref(word);
    #[cfg(target_os = "linux")]
    let count = if all { i32::MAX } else { 1 };
    #[cfg(target_os = "linux")]
    let _ = unsafe { crate::sys!(SYS_FUTEX, addr, abi::FUTEX_WAKE_PRIVATE, count) };
    #[cfg(target_os = "macos")]
    let _ = unsafe { __ulock_wake(if all { 0x01000101 } else { 0x01000001 }, addr, 0) };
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

/// Bounded, fork-safe once cell backed by `init_once`.
pub struct BoundedOnce<T>(pub(crate) AtomicU32, UnsafeCell<Option<T>>);
unsafe impl<T: Send + Sync> Sync for BoundedOnce<T> {}
unsafe impl<T: Send> Send for BoundedOnce<T> {}
impl<T> Default for BoundedOnce<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> BoundedOnce<T> {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0), UnsafeCell::new(None))
    }
    pub fn get(&self) -> Option<&T> {
        (self.0.load(Acquire) == 2).then(|| unsafe { (*self.1.get()).as_ref() })?
    }
    pub fn get_or_try_init(&self, init: impl FnOnce() -> Option<T>) -> Option<&T> {
        let put = || {
            let Some(val) = init() else { return false };
            unsafe { *self.1.get() = Some(val) };
            true
        };
        init_once(&self.0, || false, put);
        self.get()
    }
    pub fn get_or_init(&self, init: impl FnOnce() -> T) -> Option<&T> {
        self.get_or_try_init(|| Some(init()))
    }
    pub fn take(&mut self) -> Option<T> {
        *self.0.get_mut() = 0;
        self.1.get_mut().take()
    }
}

const WRITER: u32 = 1 << 31;
const WAITER: u32 = 1 << 30;
const LOW: u32 = WAITER - 1;

fn pid_tag() -> u32 {
    (super::os::local_pid() as u32 & LOW).max(1)
}

/// Bounded, zero-init, fork-safe `no_std` reader-writer lock backed by private futex/ulock.
/// State word: `0` free, `1..=LOW` readers, `WRITER | pid` exclusive writer, `WAITER` sleeper bit.
pub struct BoundedLock<T>(pub(crate) AtomicU32, UnsafeCell<T>);
unsafe impl<T: Send> Send for BoundedLock<T> {}
unsafe impl<T: Send + Sync> Sync for BoundedLock<T> {}
impl<T: Default> Default for BoundedLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}
impl<T> BoundedLock<T> {
    pub const fn new(value: T) -> Self {
        Self(AtomicU32::new(0), UnsafeCell::new(value))
    }
    pub fn get_mut(&mut self) -> &mut T {
        self.1.get_mut()
    }
    fn acquire(&self, next: impl Fn(u32) -> Option<u32>) -> bool {
        let cas = |cur, dst, ord| self.0.compare_exchange(cur, dst, ord, Relaxed).is_ok();
        for _ in 0..2_000 {
            let cur = self.0.load(Acquire);
            if let Some(target) = next(cur) {
                return_if!(cas(cur, target, Acquire), true);
                continue;
            }
            return_if!(cur & WRITER != 0 && cur & LOW != pid_tag(), false);
            let wait = cur | WAITER;
            if cur == wait || cas(cur, wait, Relaxed) {
                wait_once(&self.0, wait);
            }
        }
        false
    }
    pub fn try_lock<R>(&self, run: impl FnOnce(&mut T) -> R) -> Option<R> {
        let tag = WRITER | pid_tag();
        let next = |cur| (cur & !WAITER == 0).then_some(tag | cur);
        return_if!(!self.acquire(next), None);
        let _unlock = core::mem::DropGuard::new(&self.0, |state| {
            if state.swap(0, Release) & WAITER != 0 {
                wake(state, true);
            }
        });
        Some(run(unsafe { &mut *self.1.get() }))
    }
    pub fn try_read<R>(&self, run: impl FnOnce(&T) -> R) -> Option<R> {
        let next = |cur| (cur & (WRITER | WAITER) == 0 && cur < LOW).then_some(cur + 1);
        return_if!(!self.acquire(next), None);
        let _unlock = core::mem::DropGuard::new(&self.0, |state| {
            if state.fetch_sub(1, Release) == WAITER | 1
                && state.compare_exchange(WAITER, 0, Release, Relaxed).is_ok()
            {
                wake(state, true);
            }
        });
        Some(run(unsafe { &*self.1.get() }))
    }
}

/// Caller-synchronized static `.bss` storage.
pub struct Bss<T>(pub UnsafeCell<T>);
unsafe impl<T> Sync for Bss<T> {}
impl<T> Bss<T> {
    pub const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }
}
