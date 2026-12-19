/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#![no_std]
#![deny(clippy::unwrap_used)]

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

// `compiler_builtins` retains a weak reference to the EH personality. With
// `panic = "abort"` unwinding is never emitted, so the routine is never
// invoked; defining it keeps the staticlib self-contained and linkable into
// shared libraries built with `--no-undefined`.
#[cfg(not(test))]
#[no_mangle]
extern "C" fn rust_eh_personality() -> i32 {
    0
}

pub mod ctrl_state;
pub mod shm_atomic;
pub mod shm_region;
