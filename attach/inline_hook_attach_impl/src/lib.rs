// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
extern crate bpftime_runtime_rs;
use bpftime_attach_common::{linux::symbol, Addr, Str};
include!("../../common/callback.rs");
mod inline_hook;
pub use inline_hook::{bpftime_inline_hook_reclaim_quiescent as reclaim_quiescent, register};
const ALLOW_SELF: bool = true;
include!("../../common/resolver.rs");

fn find(module: &CStr, sym: Option<&CStr>) -> usize {
    let mut pc = 0;
    maps::image(module, |path, base| {
        pc = sym.map_or(base, |name| symbol(path, base, name).unwrap_or(0));
        pc != 0
    });
    pc
}

fn module_path(name: &CStr) -> &CStr {
    if name.is_empty() {
        c"/proc/self/exe"
    } else {
        name
    }
}

fn lookup(name: &CStr, sym: bool) -> usize {
    if sym {
        find(c"", Some(name))
    } else {
        find(module_path(name), None)
    }
}

fn symbolic(module: &CStr, key: &CStr) -> Option<usize> {
    Some(find(module_path(module), Some(key)))
}
