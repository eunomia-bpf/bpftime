/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Panic-free, dependency-free `no_std` core of the bpftime runtime.
//!
//! Every module operates on raw pointers into preallocated flat shared
//! memory: no `alloc`, no `&[u8]`/`&mut [u8]` over cross-process memory, no
//! panicking arithmetic or indexing. The crate profiles set `panic = "abort"`
//! and the shared link-time panic handler calls an undefined symbol on
//! purpose, so any reachable panic fails the link instead of pulling an
//! unwinding runtime or heap allocator into the static archive.
//!
//! # Safety
//! For unsafe operations, keep the shared session mapped and the referenced
//! handles live. Pointers must cover the specified sizes, strings must be
//! terminated, and output buffers must be writable. Registered callbacks and
//! their contexts must remain valid until deregistration and quiescence.

#![no_std]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]

// Short-circuit validation without evaluating the error path on success.
macro_rules! return_if {
    ($condition:expr) => {
        return_if!($condition, ())
    };
    ($condition:expr, $value:expr $(,)?) => {
        if $condition {
            return $value;
        }
    };
}

// A failed lookup at the ABI edge must return the caller's sentinel.
macro_rules! some_or_return {
    ($value:expr, $miss:expr $(,)?) => {
        match $value {
            Some(v) => v,
            None => return $miss,
        }
    };
}

// Preserve the negative status when a fallible operation reaches an ABI callback.
macro_rules! status {
    ($result:expr) => {
        match $result {
            Ok(v) => v,
            Err(code) => return code as _,
        }
    };
}

// Single-expression C entry points share the same export attributes.
// The header generator reads each signature directly from the invocation.
macro_rules! export {
    (unsafe fn $($rest:tt)*) => { export!(@emit [unsafe] $($rest)*); };
    (fn $($rest:tt)*) => { export!(@emit [] $($rest)*); };
    (@emit [$($s:tt)*] $name:ident($($arg:tt)*) $(-> $ret:ty)? => $body:expr) => {
        #[no_mangle]
        pub $($s)* extern "C" fn $name($($arg)*) $(-> $ret)? { $body }
    };
}

// The header generator selects the records used by native callers.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty = $default:expr),+ $(,)? }) => {
        record!($name { $($field: $ty),+ });
        impl Default for $name {
            fn default() -> Self { Self { $($field: $default),+ } }
        }
    };
    ($name:ident { $($field:ident: $ty:ty),* $(,)? } $(, $derive:ident)*) => {
        #[repr(C)]
        #[derive($($derive),*)]
        pub struct $name { $(pub $field: $ty,)* }
    };
}
// Run each case in its fixture. Keep a distinct test entry point so the
// child process can select it by name, including for parallel test runs.
#[cfg(test)]
macro_rules! fixture {
    ($setup:ident, $name:ident, $body:expr) => {
        #[test]
        fn $name() {
            $setup($body)
        }
    };
}

#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod attach;
pub mod btf;
use bpftime_attach_common::tls;
pub use btf::TaskStruct;
mod config;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod ffi;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod handler;
mod logger;
mod map;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod prog;
mod shm;
mod sys;

pub use attach::owner::*;
pub use config::{apply as apply_config, bootstrap, BootstrapConfig, RuntimeConfig};
pub use ffi::*;
pub use handler::{ring::*, storage::*, table::*};
pub use logger::{LogRecord, LogRing};
pub use map::dispatch::{
    is_gpu as map_is_gpu, ARRAY as ARRAY_MAP, GPU_KERNEL_SHARED_ARRAY_MAP, PROG_ARRAY, RINGBUF,
};
pub use map::hash::{hash_bytes, next_prime as hash_next_prime};
pub use map::MapAttr;
#[cfg(target_os = "linux")]
pub use prog::iter::*;
pub use prog::tail::drop_targets;
pub use prog::{
    adapters::*,
    ufunc::{register as register_ufunc, resolve as resolve_ufunc, Ufunc},
    vm::*,
};
pub use shm::{
    async_ring::*,
    segment::{created as bpftime_created, state_mapping},
    session::rules as async_rules,
};
pub use sys::platform::{
    bpftime_possible_cpus, bpftime_vcpu_slot_count, my_sched_getcpu, tls as execution_tls,
};
#[cfg(target_os = "linux")]
pub use sys::shm::{lock as lifecycle_lock, unlock as lifecycle_unlock};
pub use sys::task::tls as helper_tls;
pub use sys::task::{
    bpftime_callback_state, Callbacks, Override, PerfSample, ThreadState, ZERO_STACK,
};

use core::ffi::{c_char, c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::Ordering::Release;
use map::{BloomFilter, MapPlan, QueueStackMap};
use sys::{
    helpers::local_pid,
    task::{tls, PROCESS},
};
type Ptr = *mut c_void;
type Name = *const c_char;
const INVALID: i32 = -sys::EINVAL as i32;
const MISSING: i32 = -sys::ENOENT as i32;
// Consume each value before the next getenv. As in C, callers must keep
// the environment stable during startup/reload.
pub fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    extern "C" {
        fn getenv(name: Name) -> Name;
    }
    let p = unsafe { getenv(key.as_ptr()) };
    read((!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() }))
}
pub(crate) unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    CStr::from_ptr(p).to_bytes()
}
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00101")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static START: unsafe extern "C" fn() = startup;
unsafe extern "C" fn startup() {
    extern "C" {
        fn pthread_atfork(a: extern "C" fn(), b: usize, c: unsafe extern "C" fn()) -> i32;
    }
    #[cfg(target_os = "linux")]
    sys::helpers::init_vdso();
    defaults();
    PROCESS
        .fork_ready
        .store(pthread_atfork(before_fork, 0, after_fork) == 0, Release);
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
pub(crate) mod tests;
