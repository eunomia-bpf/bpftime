// SPDX-License-Identifier: MIT
macro_rules! ensure {
    ($ok:expr, $($message:tt)+) => {
        if !$ok { return Err(format!($($message)+).into()); }
    };
}
pub mod abi {
    use core::ffi::{c_char, c_void};
    use core::sync::atomic::{AtomicU32, AtomicU64};
    type Name = *const c_char;
    type Native = Option<unsafe extern "C" fn(*mut c_void, usize) -> u64>;
    include!(concat!(env!("OUT_DIR"), "/abi.rs"));
}
#[cfg(feature = "cli")]
mod cli;
mod ffi;
pub use ffi::*;
mod json;
mod shm_json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
