// SPDX-License-Identifier: MIT
use bpftime_runtime::*;
use core::ffi::{c_void, CStr};
use core::ptr::null_mut;
#[cfg_attr(all(test, not(feature = "context")), allow(dead_code))]
mod local_epoll;
#[cfg_attr(test, allow(unused_imports))]
#[cfg_attr(
    any(test, target_os = "macos", not(feature = "context")),
    allow(dead_code)
)]
mod sys;
use crate::sys::*;
#[cfg_attr(test, allow(dead_code, reason = "preload-only test helpers"))]
mod log_output;
pub use log_output::{bpftime_setup_cli_logging, message};
pub type LogFile = log_output::Output<0>;

type Ptr = *mut c_void;
use bpftime_runtime::sys::abi::EBADF;
const EINVAL: i32 = bpftime_runtime::sys::abi::EINVAL as i32;
const ENOSPC: i32 = bpftime_runtime::sys::abi::ENOSPC as i32;

#[cfg(target_os = "linux")]
fn native<T: From<i32> + PartialEq>(rc: T) -> T {
    return_if!(rc == (-1).into(), (-host_errno().max(1)).into());
    rc
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, derive(Default, Clone, Copy, PartialEq))]
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(packed))]
struct Event {
    events: u32,
    data: u64,
}

fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    bpftime_runtime::env(key, |v| read(v.filter(|s| !s.is_empty())))
}
