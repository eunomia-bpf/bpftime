// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod inline_hook;
pub use inline_hook::{reclaim_quiescent, register};
