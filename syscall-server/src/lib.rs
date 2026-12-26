// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

#[cfg(test)]
extern crate std;

include!("standalone.rs");

#[cfg(all(any(test, feature = "context"), target_os = "linux"))]
#[macro_use]
mod context;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod maps;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod rootless_map_files;
#[cfg(all(linux_sampler, feature = "notifier"))]
#[cfg(any(all(not(test), feature = "preload"), all(test, native_tests)))]
mod seccomp_notifier;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod utils;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
use bpftime_attach_common::Str as Name;
