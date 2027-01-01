// SPDX-License-Identifier: MIT
#![no_std]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;
#[cfg(feature = "cuda")]
use bpftime_nv_attach_impl as _;

#[cfg(test)]
extern crate std;

include!("standalone.rs");

#[cfg(not(feature = "standalone"))]
#[cfg(all(any(test, feature = "context"), target_os = "linux"))]
#[macro_use]
mod context;
#[cfg(not(feature = "standalone"))]
#[cfg(all(linux_sampler, feature = "notifier"))]
#[cfg(any(all(not(test), feature = "preload"), all(test, native_tests)))]
mod seccomp_notifier;
#[cfg(not(feature = "standalone"))]
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod utils;
#[cfg(not(feature = "standalone"))]
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
use bpftime_runtime::Str as Name;
