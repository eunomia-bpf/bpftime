// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
include!("../../common/panic.rs");
use bpftime_attach_common::{Addr, Str};
include!("../../common/callback.rs");
mod inline_hook;
use inline_hook::lookup;
const ALLOW_SELF: bool = true;
include!("../../common/resolver.rs");
fn symbolic(module: &CStr, key: &CStr) -> Option<usize> {
    let path = if module.is_empty() {
        c"/proc/self/exe"
    } else {
        module
    };
    Some(inline_hook::find(path, Some(key)))
}
