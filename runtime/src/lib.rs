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

//! # Safety
//! Keep shared storage mapped and descriptors live during unsafe operations.
//! A borrowed handler expires on removal or session teardown. Keep callbacks
//! and their contexts live until all invocations finish. Raw inputs must span
//! the requested length, strings must be terminated and outputs writable.
#![no_std]
#![allow(
    clippy::missing_safety_doc,
    reason = "Unsafe operations share the session and buffer contract above."
)]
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

// The header generator selects the records used by native callers.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? } $(, $derive:ident)*) => {
        #[repr(C)]
        #[derive($($derive),*)]
        pub struct $name { $(pub $field: $ty,)* }
    };
}

pub mod attach;
pub mod config;
mod ffi;
pub mod handler;
pub mod logger;
pub mod map;
#[path = "../bpf/mod.rs"]
pub mod prog;
pub mod shm;
mod sys;
use crate::map::lpm_trie::Header as Trie;
use crate::prog::audit::Insn;
use crate::prog::ufunc;
use crate::shm::lock::ShmLock;
use crate::shm::ring::{Ring, Wrap};
use crate::shm::{handler_manager, segment};
use crate::sys::platform;
use crate::sys::{fail, load32, load64, store32, store64, EINVAL};
use crate::{
    map::{
        dispatch, hash, perf,
        ringbuf::{self, BUSY, DISCARD, HEADER},
        stack_trace,
    },
    prog::helpers::{self, algorithms},
};
use attach::{
    attached_program, callback, callback_active, destroy_program, event_generation, materialize,
    override_value, owner, walk_stack, Execution, LeaseFrame,
};
use config::{apply as apply_config, bootstrap, BootstrapConfig, RuntimeConfig};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::{copy, copy_nonoverlapping, null_mut};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use handler::{
    clear, fd_ticket, get, is_map, is_program, live_fds, perf_ready, Handler, HandlerInit, MapAttr,
    PerfData,
};
use logger::*;
use map::{
    kernel, kernel_run, map_lookup_percpu, publish_record, ring_view, stack_map, storage, MapPlan,
    QueueStackMap,
};
use prog::{
    async_flags, claim_or_get_async_slot, comm, current_link, in_segment, local_identity,
    local_pid, register_group, sample, tls, trigger, HelperTls, PerfSample, ProbeWindow, ProgState,
    Program, StackBounds, Ufunc, COMM, EFAULT,
};
use shm::*;

// Consume each value before the next getenv. As in C, callers must keep
// the environment stable during startup/reload.
pub(crate) fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    extern "C" {
        fn getenv(name: Name) -> Name;
    }
    let p = unsafe { getenv(key.as_ptr()) };
    read((!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() }))
}
unsafe fn write_out<T>(out: *mut T, value: T) {
    if !out.is_null() {
        out.write(value)
    }
}
type Name = *const c_char;
pub(crate) type Ptr = *mut c_void;
pub(crate) unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    CStr::from_ptr(p).to_bytes()
}
unsafe extern "C" fn after_fork() {
    owner::after_fork();
    sys::task::after_fork();
    if let Some(k) = kernel() {
        (k.after_fork)();
    }
    COMM.store(null_mut(), Release);
    #[cfg(target_os = "linux")]
    helpers::identity::reset()
}
pub(crate) static mut FORK_STATUS: i32 = -1;
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00101")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static START: unsafe extern "C" fn() = startup;
unsafe extern "C" fn startup() {
    extern "C" {
        fn pthread_atfork(a: usize, b: usize, c: unsafe extern "C" fn()) -> i32;
    }
    #[cfg(target_os = "linux")]
    sys::helpers::init_vdso();
    defaults();
    sys::task::init();
    FORK_STATUS = pthread_atfork(0, 0, after_fork);
}
#[cfg(test)]
#[path = "../test/runtime.rs"]
mod tests;
