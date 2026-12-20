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

// compiler_builtins in the staticlib keeps a weak DW.ref to the EH
// personality routine. The crate is built with panic = "abort", so unwinding
// never runs; define the symbol locally to keep the C++ link self-contained
// (no libstd/libunwind dependency on the runtime link line).
#[cfg(not(test))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

pub mod array_map;
pub mod ringbuf_perf;
pub mod lpm_trie;
pub mod helpers;
pub mod misc_maps;
pub mod hash_map;
pub mod shm_atomic;
pub mod config;
pub mod ufunc;
pub mod handler_manager;
