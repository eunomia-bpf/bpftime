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
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use linux::*;

/// # Safety
/// The arguments must satisfy the kernel contract for the selected system call.
#[allow(unsafe_code)]
pub unsafe fn raw(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    return unsafe { linux::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) } as i64;
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = (nr, a, b, c, d, e, f);
        if cfg!(target_os = "macos") {
            -78
        } else {
            -38
        }
    }
}
extern crate bpftime_runtime;
