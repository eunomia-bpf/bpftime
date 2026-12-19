//! no_std Rust core of the bpftime runtime.
//!
//! This crate has zero external dependencies and never links libc heap,
//! unwinding, or panic support: every reachable panic would pull in the
//! undefined `__bpftime_nostd_panic_forbidden` symbol below and fail both the
//! final link and `check_symbols.py`. All code therefore uses explicit bounds
//! checks, raw-pointer address arithmetic, and checked integer math only.
#![no_std]
#![deny(clippy::unwrap_used)]

pub mod lpm_trie;
pub mod shm_atomic;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    // Safety: the symbol is intentionally undefined so that any reachable
    // panic path fails to link instead of pulling a panic runtime into the
    // agent. Reachable panics are a build-time bug, never a runtime event.
    unsafe { __bpftime_nostd_panic_forbidden() }
}
