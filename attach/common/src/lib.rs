// SPDX-License-Identifier: MIT
#![no_std]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#![deny(unsafe_code)]

#[cfg(target_os = "linux")]
pub use bpftime_runtime::linux::LongPath;
pub use bpftime_runtime::{
    maps, process_attach_callbacks_suppressed, return_if, some_or_return, Addr, Path, Str,
};

#[macro_use]
pub mod raw;
#[cfg(target_os = "linux")]
pub use raw as linux;
#[cfg(feature = "uprobe")]
pub use raw::UprobeRead;

pub mod elf {
    #[cfg(target_os = "linux")]
    pub use crate::raw::{dl_iterate_phdr, dladdr};
    use crate::{Addr, Str};
    pub use bpftime_runtime::elf::*;

    /// Shared prefix of Linux dl_phdr_info.
    #[repr(C)]
    pub struct Module {
        pub bias: usize,
        pub name: Str,
        pub headers: *const Phdr,
        pub count: u16,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct DlInfo {
        pub file: Str,
        pub base: Addr,
        pub name: Str,
        pub addr: Addr,
    }
}

#[cfg(all(target_os = "linux", feature = "uprobe"))]
pub mod uprobe {
    pub use bpftime_runtime::maps::offset as module_offset;
    use core::ffi::CStr;
    pub fn module_base(name: &CStr) -> usize {
        bpftime_runtime::maps::image(name, None)
    }
    pub fn is_module_mapped(name: &CStr) -> bool {
        bpftime_runtime::maps::uprobe_mapped(name, cfg!(feature = "inline-hook"))
    }
    pub fn parse(arg: &CStr) -> Result<usize, i32> {
        bpftime_runtime::maps::uprobe_parse(arg, cfg!(feature = "inline-hook"))
    }
}

/// End of the ModR/M operand, including any SIB and displacement.
/// Long mode has the same displacement widths with 32-bit addresses.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn modrm_end(code: &[u8], i: usize) -> Option<usize> {
    let m = *code.get(i)?;
    let mode = m >> 6;
    let sib = mode != 3 && m & 7 == 4;
    let base = if sib { *code.get(i + 1)? } else { m } & 7;
    let disp = match (mode, base) {
        (0, 5) | (2, _) => 4,
        (1, _) => 1,
        _ => 0,
    };
    let end = i + 1 + usize::from(sib) + disp;
    (end <= code.len()).then_some(end)
}
