// SPDX-License-Identifier: MIT
#![no_std]
#![deny(unsafe_code)]

pub use bpftime_runtime::sys::{
    elf, headers, lines, maps, number, process_attach_callbacks_suppressed,
};
pub use bpftime_runtime::{device_program, return_if, some_or_return, tls, Addr, Path, Str};
#[cfg(target_os = "linux")]
pub use bpftime_runtime::{linux, sys::raw::LongPath};

#[macro_use]
pub mod raw;
#[cfg(target_os = "linux")]
pub use raw as linux;
#[cfg(target_os = "linux")]
pub use raw as sys;
pub use raw::{register_helpers, Helper};
pub mod target {
    use core::ffi::CStr;

    pub fn decimal(bytes: &[u8]) -> Option<usize> {
        crate::number(bytes, 10)?.try_into().ok()
    }

    pub fn parse(
        arg: &CStr,
        path: &mut [u8],
        resolve: impl FnOnce(&mut [u8], &CStr) -> Result<usize, i32>,
    ) -> Result<usize, i32> {
        let bytes = arg.to_bytes();
        let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
            return decimal(bytes).ok_or(-22);
        };
        if i >= 4096 || i + 1 == bytes.len() {
            return Err(-22);
        }
        let module = path.get_mut(..=i).ok_or(-22)?;
        module[..i].copy_from_slice(&bytes[..i]);
        module[i] = 0;
        let addr = resolve(path, &arg[i + 1..])?;
        (addr != 0).then_some(addr).ok_or(-2)
    }
}
#[cfg(all(target_os = "linux", feature = "uprobe"))]
pub mod uprobe;

/// End of the ModR/M operand, including any SIB and displacement.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn modrm_end(code: &[u8], i: usize) -> Option<usize> {
    let m = *code.get(i)?;
    let mode = m >> 6;
    let sib = mode != 3 && m & 7 == 4;
    let base = if sib { *code.get(i + 1)? } else { m } & 7;
    let displacement = match (mode, base) {
        (0, 5) | (2, _) => 4,
        (1, _) => 1,
        _ => 0,
    };
    let end = i + 1 + usize::from(sib) + displacement;
    (end <= code.len()).then_some(end)
}
