// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// Keep a relocatable entry even when the body becomes a tail branch.
// AArch64 rejects system instructions, including the architectural NOP.
#[inline(always)]
pub fn probe_point() {
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("mov x0, x0", options(nostack));
        #[cfg(not(target_arch = "aarch64"))]
        core::arch::asm!("nop", options(nostack));
    }
}

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::thread;

struct Stop<'a>(&'a AtomicBool);
impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

pub fn under_load<T>(call: impl Fn(u64, u64) + Sync, exercise: impl FnOnce() -> T) -> T {
    let stop = AtomicBool::new(false);
    let ready = std::sync::Barrier::new(5);
    let calls = AtomicUsize::new(0);
    let result = thread::scope(|s| {
        let worker = |id| {
            ready.wait();
            let mut i = 0;
            while !stop.load(Relaxed) {
                call(id, i);
                calls.fetch_add(1, Relaxed);
                i += 1;
            }
        };
        for i in 0..4 {
            s.spawn(move || worker(i));
        }
        ready.wait();
        let _stop = Stop(&stop);
        exercise()
    });
    assert!(calls.load(Relaxed) > 0);
    result
}
