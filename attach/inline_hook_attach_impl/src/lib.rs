// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use bpftime_attach_base::process_attach_callbacks_suppressed;
pub use bpftime_attach_common::uprobe::{
    bpftime_local_symbol, bpftime_uprobe_mapped, bpftime_uprobe_parse, bpftime_uprobe_path,
    bpftime_uprobe_target,
};
mod inline_hook;
pub use inline_hook::{bpftime_inline_hook_reclaim_quiescent as reclaim_quiescent, register};
