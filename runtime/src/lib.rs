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

// Some `compiler_builtins` builds (notably aarch64 Linux on older stable
// toolchains) keep a DWARF EH reference `DW.ref.rust_eh_personality` even
// though panics abort rather than unwind. Define the symbol the metadata
// points at so the static archive links standalone into the C++ runtime.
// It is never entered: `panic = "abort"` means unwinding never starts.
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
