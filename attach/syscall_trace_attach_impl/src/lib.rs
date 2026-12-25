// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
pub use bpftime_attach_common::process_attach_callbacks_suppressed;
use bpftime_attach_common::{Addr, Str};
pub mod syscall_ffi;
pub use syscall_ffi::{
    bpftime_trace_end, bpftime_trace_register, bpftime_trace_start, install_syscall_hook,
};
pub use syscall_table::Probe;
mod syscall_table;
mod syscall_trace;
