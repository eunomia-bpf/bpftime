// SPDX-License-Identifier: MIT
#![no_std]

#[no_mangle]
#[inline(never)]
pub extern "C" fn leaf(x: u64) -> u64 {
    core::hint::black_box(x) + 5
}

#[cfg(not(target_arch = "aarch64"))]
#[no_mangle]
#[inline(never)]
pub extern "C" fn chain(x: u64) -> u64 {
    if x == 1 {
        leaf(x)
    } else {
        chain(core::hint::black_box(x - 1)) + core::hint::black_box(x)
    }
}

// AArch64 keeps frame records for non-leaf functions even with forced frame
// pointers disabled. Save the return address without linking a frame record.
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[unsafe(naked)]
pub extern "C" fn chain(x: u64) -> u64 {
    core::arch::naked_asm!(
        "cmp x0, #1",
        "b.ne 2f",
        "b {leaf}",
        "2:",
        "stp x0, x30, [sp, #-16]!",
        "sub x0, x0, #1",
        "bl {chain}",
        "ldp x1, x30, [sp], #16",
        "add x0, x0, x1",
        "ret",
        leaf = sym leaf,
        chain = sym chain,
    )
}
