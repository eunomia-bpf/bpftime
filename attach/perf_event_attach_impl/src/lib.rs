// SPDX-License-Identifier: MIT
#![cfg_attr(not(any(test, feature = "native-tests")), no_std)]

#[cfg(all(feature = "native-tests", target_os = "linux"))]
#[doc(hidden)]
pub mod support;

core::cfg_select! {
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")) => {
        pub mod linux;
        pub use crate::linux::{os, Sampler};
        use bpftime_attach_common::sys::raw as syscall;
    }
    _ => {
        #[allow(unsafe_code)]
        unsafe fn syscall(_: usize, _: [usize; 6]) -> isize {
            if cfg!(target_os = "macos") { -78 } else { -38 }
        }
    }
}

/// # Safety
/// The arguments must satisfy the kernel contract for the selected system call.
#[allow(unsafe_code)]
pub unsafe fn raw(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    unsafe { syscall(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
}
extern crate bpftime_runtime;
