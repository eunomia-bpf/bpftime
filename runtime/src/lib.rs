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

pub mod ctrl_state;
pub mod shm_atomic;
pub mod shm_region;
