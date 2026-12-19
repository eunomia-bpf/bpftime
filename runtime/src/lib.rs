/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#![no_std]
#![deny(clippy::unwrap_used)]

pub mod helpers;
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
