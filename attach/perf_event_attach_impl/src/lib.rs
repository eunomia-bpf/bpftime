// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![cfg_attr(not(any(test, feature = "native-tests")), no_std)]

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
pub use crate::linux::Sampler;
extern crate bpftime_runtime;
