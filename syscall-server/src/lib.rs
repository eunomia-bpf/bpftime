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
#[cfg(all(target_os = "linux", any(feature = "context", test)))]
mod btf;
#[cfg(all(any(test, feature = "context"), target_os = "linux"))]
mod context;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod maps;
#[cfg(all(
    feature = "preload",
    not(test),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod rootless_agent;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod rootless_map_files;
#[cfg(all(
    feature = "notifier",
    any(not(test), native_tests),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod seccomp_notifier;
#[cfg(any(test, feature = "context", feature = "notifier"))]
mod utils;

include!("standalone.rs");
