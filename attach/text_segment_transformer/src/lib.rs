// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
#[cfg(target_arch = "x86_64")]
mod executable;
#[cfg(all(target_arch = "x86_64", not(test)))]
mod trampoline;
#[cfg(not(test))]
mod transformer;
#[cfg(target_arch = "x86_64")]
mod x86_decode;
