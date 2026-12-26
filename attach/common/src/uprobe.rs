// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
use core::ffi::CStr;

pub use crate::raw::{bpftime_uprobe_mapped, bpftime_uprobe_parse};

fn map_file(name: &CStr) -> Option<(u32, u64, u64)> {
    let self_pid = cfg!(feature = "inline-hook").then(|| crate::raw::getpid() as u32);
    maps::parse_map_file_raw(name.to_bytes(), self_pid)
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

fn resolve_map(pid: u32, lo: u64, hi: u64, buf: &mut Path) -> Option<&CStr> {
    return_if!(
        pid != crate::raw::getpid() as u32 || lo >= hi || !maps::resolve(lo, hi, buf),
        None
    );
    CStr::from_bytes_until_nul(buf).ok()
}

pub(crate) fn is_module_mapped(name: &CStr) -> bool {
    return_if!(name.is_empty(), true);
    let Some((pid, lo, hi)) = map_file(name) else {
        return module_base(name) != 0;
    };
    // Only map_files needs scratch space. Finish the scan before lookup reopens maps.
    LongPath::default()
        .get()
        .and_then(|p| resolve_map(pid, lo, hi, p))
        .is_some_and(|p| module_base(p) != 0)
}

pub fn target(arg: &CStr, path: &mut [u8]) -> Result<usize, i32> {
    target::parse(arg, path, |path, key| {
        let mut module = CStr::from_bytes_until_nul(path).map_err(|_| -22)?;
        if let Some((pid, lo, hi)) = map_file(module) {
            let buf: &mut Path = path.try_into().map_err(|_| -22)?;
            module = resolve_map(pid, lo, hi, buf).ok_or(-2)?;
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
