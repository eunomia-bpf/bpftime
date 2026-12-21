// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
include!("../../common/panic.rs");
#[cfg(not(test))]
use bpftime_attach_common::{Addr, Str};
#[cfg(target_arch = "x86_64")]
mod executable;
#[cfg(target_arch = "x86_64")]
mod trampoline;
#[cfg(not(test))]
mod transformer;
