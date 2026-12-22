// SPDX-License-Identifier: MIT
#[cfg(feature = "llvmbpf-compiler")]
#[path = "aot/lib.rs"]
pub mod compiler;
#[cfg(feature = "verifier")]
use bpftime_verifier as _;
