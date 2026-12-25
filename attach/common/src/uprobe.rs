// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
use core::ffi::CStr;

pub use crate::raw::{bpftime_uprobe_mapped, bpftime_uprobe_parse};

fn map_file(name: &CStr) -> Option<(u32, u64, u64)> {
    let (pid, rest) = name
        .to_str()
        .ok()?
        .strip_prefix("/proc/")?
        .split_once('/')?;
    let (lo, hi) = rest.strip_prefix("map_files/")?.split_once('-')?;
    let hex = |s: &str| {
        let digits = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"));
        u64::from_str_radix(digits.unwrap_or(s), 16).ok()
    };
    let pid = if cfg!(feature = "inline-hook") && pid == "self" {
        crate::raw::getpid() as u32
    } else {
        pid.parse().ok()?
    };
    Some((pid, hex(lo)?, hex(hi)?))
}

#[test]
fn complete_map_file_names_only() {
    assert_eq!(map_file(c"/proc/0/map_files/ab-FF"), Some((0, 171, 255)));
    assert_eq!(map_file(c"/proc/0/map_files/ab-cd (deleted)"), None);
    assert_eq!(map_file(c"/proc/0/map_files/ab-"), None);
    assert_eq!(map_file(c"/proc/0/map_files/ab-10000000000000000"), None);
}

pub use maps::offset as module_offset;

pub fn module_base(name: &CStr) -> usize {
    maps::image(name, None)
}

pub(crate) fn is_module_mapped(name: &CStr) -> bool {
    return_if!(name.is_empty(), true);
    let Some((pid, lo, hi)) = map_file(name) else {
        return module_base(name) != 0;
    };
    // Only map_files needs scratch space. Finish the scan before lookup reopens maps.
    pid == crate::raw::getpid() as u32
        && lo < hi
        && LongPath::default().get().is_some_and(|p| {
            maps::resolve(lo, hi, p)
                && CStr::from_bytes_until_nul(p).is_ok_and(|p| module_base(p) != 0)
        })
}

pub fn target(arg: &CStr, path: &mut [u8]) -> Result<usize, i32> {
    target::parse(arg, path, |path, key| {
        let mut module = CStr::from_bytes_until_nul(path).map_err(|_| -22)?;
        if let Some((pid, lo, hi)) = map_file(module) {
            let buf: &mut Path = path.try_into().map_err(|_| -22)?;
            return_if!(
                pid != crate::raw::getpid() as u32 || lo >= hi || !maps::resolve(lo, hi, buf),
                Err(-2)
            );
            module = CStr::from_bytes_until_nul(buf).map_err(|_| -2)?;
        }
        if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
            let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
            module_offset(module, offset).ok_or(-2)
        } else {
            #[cfg(feature = "inline-hook")]
            return Ok(maps::image(module, Some(key)));
            #[cfg(not(feature = "inline-hook"))]
            Err(-22)
        }
    })
}
