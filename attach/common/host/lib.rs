// SPDX-License-Identifier: MIT
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
macro_rules! ensure {
    ($ok:expr, $message:literal) => {
        if !$ok {
            return Err($message.into());
        }
    };
}
pub mod cuobjdump;
pub mod json;
pub mod protocol;
