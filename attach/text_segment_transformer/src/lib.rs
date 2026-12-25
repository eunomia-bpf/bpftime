// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
#[cfg(not(test))]
use bpftime_attach_common::{Addr, Str};
#[cfg(target_arch = "x86_64")]
mod executable;
#[cfg(target_arch = "x86_64")]
mod trampoline;
#[cfg(not(test))]
mod transformer;
#[cfg(target_arch = "x86_64")]
mod x86_decode;
