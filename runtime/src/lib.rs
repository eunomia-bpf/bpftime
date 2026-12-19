//! no_std primitives for the bpftime runtime crate.
//!
//! This crate never links libc, the heap, or unwinding. Every reachable panic
//! would reference the undefined `__bpftime_nostd_panic_forbidden` symbol and
//! therefore fail to link; the `check_symbols.py` gate enforces the same rule
//! on the produced static archive.
#![no_std]
#![deny(clippy::unwrap_used)]

pub mod ringbuf;
pub mod shm_atomic;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}
