// SPDX-License-Identifier: MIT
#![no_std]
pub extern crate verihook;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn ih_unreachable_panic() -> !;
    }
    unsafe { ih_unreachable_panic() }
}
