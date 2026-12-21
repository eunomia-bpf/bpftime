// SPDX-License-Identifier: MIT
#![no_std]

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn syscall_hooker_asm();
    fn call_orig_syscall();
}

#[no_mangle]
extern "C" fn main() -> i32 {
    #[cfg(target_arch = "x86_64")]
    for symbol in [
        syscall_hooker_asm as *const (),
        call_orig_syscall as *const (),
    ] {
        if core::hint::black_box(symbol).is_null() {
            return 1;
        }
    }
    0
}
