// SPDX-License-Identifier: MIT
#![no_std]

#[cfg(all(feature = "native-tests", target_os = "linux"))]
#[doc(hidden)]
pub mod support;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub mod linux;
#[cfg(target_os = "linux")]
pub use linux::*;

/// # Safety
/// The arguments must satisfy the kernel contract for the selected system call.
pub unsafe fn raw(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    linux::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod linux {
    pub fn raw(_: usize, _: [usize; 6]) -> isize {
        if cfg!(target_os = "macos") {
            -78
        } else {
            -38
        }
    }
}
extern crate bpftime_runtime;
