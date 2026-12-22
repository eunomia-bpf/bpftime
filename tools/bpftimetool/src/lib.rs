// SPDX-License-Identifier: MIT
macro_rules! ensure {
    ($ok:expr, $($message:tt)+) => {
        if !$ok { return Err(format!($($message)+).into()); }
    };
}
#[cfg(feature = "cli")]
mod cli;
mod ffi;
pub use ffi::*;
mod json;
mod shm_json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
