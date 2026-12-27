// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
use core::ffi::CStr;

fn map_file(name: &CStr) -> Option<(u32, u64, u64)> {
    let (pid, rest) = name
        .to_str()
        .ok()?
        .strip_prefix("/proc/")?
        .split_once('/')?;
    let (lo, hi) = maps::range(rest.strip_prefix("map_files/")?.as_bytes())?;
    let pid = if cfg!(feature = "inline-hook") && pid == "self" {
        crate::raw::getpid() as u32
    } else {
        pid.parse().ok()?
    };
    Some((pid, lo, hi))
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

pub fn is_module_mapped(name: &CStr) -> bool {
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

pub fn parse(arg: &CStr) -> Result<usize, i32> {
    let (mut small, mut large) = ([0; 256], LongPath::default());
    // A map_files name can expand to a full pathname.
    let short = arg.count_bytes() < small.len() && !arg.to_bytes().starts_with(b"/proc/");
    let buf: &mut [u8] = if short {
        &mut small
    } else {
        large.get().ok_or(-12)?
    };
    target::parse(arg, buf, |path, key| {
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
            module_offset(module, target::decimal(key.to_bytes()).ok_or(-22)?).ok_or(-2)
        } else {
            #[cfg(feature = "inline-hook")]
            return Ok(maps::image(module, Some(key)));
            #[cfg(not(feature = "inline-hook"))]
            Err(-22)
        }
    })
}
