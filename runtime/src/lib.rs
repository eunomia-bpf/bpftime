//! no_std core of the bpftime runtime.
//!
//! Every reachable panic fails to link: the panic handler references the
//! undefined symbol `__bpftime_nostd_panic_forbidden`, so the link-time
//! `nm -u` gate in `check_symbols.py` rejects any code path that could
//! panic (unwrap, bounds failure, integer overflow, division by zero).
#![no_std]
#![deny(clippy::unwrap_used)]

pub mod misc_maps;
pub mod shm_atomic;

#[cfg(not(test))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}
