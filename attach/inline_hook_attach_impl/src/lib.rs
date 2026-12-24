// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use bpftime_attach_common::process_attach_callbacks_suppressed;
pub use bpftime_attach_common::uprobe::{bpftime_uprobe_mapped, bpftime_uprobe_parse};
mod inline_hook;
pub use inline_hook::{reclaim_quiescent, register};
