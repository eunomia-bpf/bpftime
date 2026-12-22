// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
extern crate bpftime_runtime;
use bpftime_attach_common::{linux::symbol, Addr, Str};
include!("../../common/callback.rs");
mod inline_hook;
pub use inline_hook::{bpftime_inline_hook_reclaim_quiescent as reclaim_quiescent, register};
const ALLOW_SELF: bool = true;
include!("../../common/resolver.rs");

// An unqualified symbol searches every image. An empty module names the executable.
#[forbid(unsafe_code)]
fn find(module: Option<&CStr>, sym: Option<&CStr>) -> usize {
    let module = module.map_or(c"", |m| if m.is_empty() { c"/proc/self/exe" } else { m });
    let mut pc = 0;
    maps::image(module, |path, base| {
        pc = sym.map_or(base, |name| symbol(path, base, name).unwrap_or(0));
        pc != 0
    });
    pc
}

#[forbid(unsafe_code)]
fn lookup(name: &CStr, sym: bool) -> usize {
    find((!sym).then_some(name), sym.then_some(name))
}

#[forbid(unsafe_code)]
fn symbolic(module: &CStr, key: &CStr) -> Option<usize> {
    Some(find(Some(module), Some(key)))
}
