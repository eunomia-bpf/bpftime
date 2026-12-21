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
//! and the link-time panic handler below calls an undefined symbol on
//! purpose, so any reachable panic fails the link instead of pulling an
//! unwinding runtime or heap allocator into the static archive.

#![no_std]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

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

// Only these records are shared with C. Keep private Rust layouts out of the header.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? } $(, $derive:ident)*) => {
        #[repr(C)]
        #[derive($($derive),*)]
        pub struct $name { $(pub(crate) $field: $ty,)* }
    };
}
mod attach;
mod config;
mod ffi;
mod handler;
mod logger;
pub(crate) mod map;
pub(crate) mod prog;
pub(crate) mod shm;
mod sys;
