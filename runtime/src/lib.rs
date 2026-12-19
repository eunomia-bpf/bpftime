/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Panic-free, dependency-free `no_std` core of the bpftime runtime.
//!
//! The crate is the single Rust static library linked into the C++ runtime:
//! every module operates on raw pointers into preallocated flat shared
//! memory, with no `alloc`, no `&[u8]`/`&mut [u8]` over cross-process memory,
//! no heap allocator, and no panicking arithmetic or indexing. The panic
//! handler below calls an undefined symbol on purpose, so any reachable
//! panic fails both the final link and the `nm -u` symbol gate in
//! `check_symbols.py`.

#![no_std]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
// Intentional no_std style: the C ABI documents safety in the C header;
// pointer-to-reference transmutes and manual checked arithmetic keep debug
// UB-check panics and compiler-builtins overflow helpers out of the
// link-time zero-panic gate.
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::transmute_ptr_to_ref)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::manual_checked_ops)]

pub mod array_map;
pub mod ctrl_state;
pub mod hash_map;
pub mod helpers;
pub mod lpm_trie;
pub mod misc_maps;
pub mod ringbuf;
pub mod shm_atomic;
pub mod shm_region;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
	extern "C" {
		fn __bpftime_nostd_panic_forbidden() -> !;
	}
	// Safety: the symbol is intentionally undefined so that any reachable
	// panic path fails to link instead of pulling a panic runtime into the
	// agent. Reachable panics are a build-time bug, never a runtime event.
	unsafe { __bpftime_nostd_panic_forbidden() }
}

// The prebuilt compiler_builtins members bundled into a `staticlib` carry a
// DWARF reference to the unwinder personality routine. This crate is built
// with `panic = "abort"` and never unwinds, so provide the symbol as an
// unreachable stub instead of pulling libunwind into the runtime. It is a
// defined (never undefined) symbol, so the check_symbols.py gate is
// unaffected.
#[no_mangle]
extern "C" fn rust_eh_personality() -> ! {
	loop {}
}
