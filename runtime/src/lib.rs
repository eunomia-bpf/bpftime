//! `no_std` core of the bpftime runtime.
//!
//! Every module operates exclusively on raw pointers into cross-process
//! shared memory: no `&[u8]` / `&mut [u8]` reference is ever built over SHM,
//! no heap allocator is linked, and panics are impossible at link time.

#![no_std]
#![deny(clippy::unwrap_used)]
// Intentional no_std style: the C ABI documents safety in the C header;
// pointer-to-reference transmutes and manual multiple/checked arithmetic
// keep debug UB-check panics and compiler-builtins overflow helpers out of
// the link-time zero-panic gate.
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::transmute_ptr_to_ref)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::manual_checked_ops)]
pub mod hash_map;
pub mod shm_atomic;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

// The prebuilt compiler_builtins members bundled into a `staticlib` carry a
// DWARF reference to the unwinder personality routine. This crate is built
// with `panic = "abort"` and never unwinds, so provide the symbol as an
// unreachable stub instead of pulling libunwind into the runtime. It is a
// defined (never undefined) symbol, so the check_symbols.py gate is unaffected.
#[no_mangle]
extern "C" fn rust_eh_personality() -> ! {
    loop {}
}
