// SPDX-License-Identifier: MIT
//! Only the creator initializes zeroed, address-stable storage. Destruction
//! requires quiescence. pthread returns error codes directly.
use core::sync::atomic::{AtomicU32, Ordering::*};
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
    fn pthread_mutex_lock(m: *mut Mutex) -> i32;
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
        let mut ok = pthread_mutexattr_init(a) == 0;
        if ok {
            ok = pthread_mutexattr_setpshared(a, 1) == 0; // PROCESS_SHARED
            #[cfg(target_os = "linux")]
            if ok {
                ok = pthread_mutexattr_setrobust(a, 1) == 0; // ROBUST
            }
            ok = ok && pthread_mutex_init(self.mutex.get(), a) == 0;
            pthread_mutexattr_destroy(a);
        }
        self.state.store(ok as u32, Release);
        ok
    }
    pub unsafe fn destroy(&self) {
        if self.ready() && pthread_mutex_destroy(self.mutex.get()) == 0 {
            self.state.store(0, Release);
        }
    }
    pub fn take(&self, blocking: bool) -> Option<ShmLockGuard<'_>> {
        if !self.ready() {
            return None;
        }
        let m = self.mutex.get();
        let rc = unsafe {
            if blocking {
                pthread_mutex_lock(m)
            } else {
                pthread_mutex_trylock(m)
            }
        };
        match rc {
            0 => {}
            #[cfg(target_os = "linux")]
            130 => unsafe {
                // EOWNERDEAD transfers ownership even on trylock.
                if pthread_mutex_consistent(m) != 0 {
                    self.release();
                    return None;
                }
            },
            _ => return None,
        }
        Some(ShmLockGuard(self, PhantomData))
    }
    pub unsafe fn release(&self) {
        pthread_mutex_unlock(self.mutex.get());
    }
}
// Only the acquiring thread can drop this ownership token.
pub struct ShmLockGuard<'a>(&'a RawLock, PhantomData<*mut ()>);
impl Drop for ShmLockGuard<'_> {
    fn drop(&mut self) {
        unsafe { self.0.release() }
    }
}
