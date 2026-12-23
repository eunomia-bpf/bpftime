// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

#[cfg(test)]
extern crate std;

// POSIX dlsym returns a nullable code address. Only the caller knows the
// symbol's ABI, so conversion still requires an unsafe context at the call.
#[cfg(all(target_os = "linux", any(feature = "context", test)))]
macro_rules! symbol {
    ($p:expr, ($($ty:ty),*) -> $ret:ty) => {
        core::mem::transmute::<Ptr, Option<unsafe extern "C" fn($($ty),*) -> $ret>>($p)
    };
}
#[cfg(all(any(test, feature = "context"), target_os = "linux"))]
#[macro_use]
mod context;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod maps;
#[cfg(all(
    feature = "preload",
    not(test),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod rootless_agent;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod rootless_map_files;
#[cfg(all(
    feature = "notifier",
    any(all(not(test), feature = "preload"), all(test, native_tests)),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod seccomp_notifier;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
mod utils;

include!("standalone.rs");
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
use bpftime_attach_common::Str as Name;
