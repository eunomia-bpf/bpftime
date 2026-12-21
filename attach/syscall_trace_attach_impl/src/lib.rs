// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
include!("../../common/panic.rs");
use bpftime_attach_common::{Addr, Str};
include!("../../common/callback.rs");
mod syscall_ffi;
mod syscall_table;
mod syscall_trace;
