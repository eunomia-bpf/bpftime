// SPDX-License-Identifier: MIT
#![no_std]

extern "C" {
    fn probe_target(a: u64, b: u64) -> u64;
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn trace_4(x: u64) -> u64 {
    unsafe { probe_target(x, 3) + 1 }
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn trace_3(x: u64) -> u64 {
    trace_4(x) + 1
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn trace_2(x: u64) -> u64 {
    trace_3(x) + 2
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn trace_1(x: u64) -> u64 {
    trace_2(x) + 3
}
