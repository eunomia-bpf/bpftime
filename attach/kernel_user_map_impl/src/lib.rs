// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![deny(unsafe_code)]
//! Linux kernel-user map hooks. Only fixed headers and inline values live in SHM.
#![no_std]
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod maps;
#[cfg(target_os = "linux")]
mod perf;
#[cfg(all(not(test), target_os = "linux"))]
#[used]
#[link_section = ".init_array"]
#[allow(unsafe_code)]
static REGISTER: extern "C" fn() = register;
pub extern "C" fn register() {
    #[cfg(target_os = "linux")]
    bpftime_runtime::register_map_backend(false, &maps::BACKEND);
}
