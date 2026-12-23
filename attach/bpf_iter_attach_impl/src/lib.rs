// SPDX-License-Identifier: MIT
//! On-demand SEC("iter/task") backend. Only the syscall server links this crate.
#![no_std]

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use linux::{close, create, duplicate, is_program, link, load, replace};
