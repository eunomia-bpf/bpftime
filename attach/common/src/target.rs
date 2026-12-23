// SPDX-License-Identifier: MIT
use super::{Addr, Str};
use core::ffi::CStr;

pub fn decimal(bytes: &[u8]) -> Option<usize> {
    bytes.first()?.is_ascii_digit().then_some(())?;
    core::str::from_utf8(bytes).ok()?.parse().ok()
}

/// # Safety
/// Supply disjoint input, output and space for the terminated module name.
pub unsafe fn parse(
    arg: Str,
    path: *mut u8,
    out: *mut Addr,
    resolve: impl FnOnce(*mut u8, &CStr) -> Result<Addr, i32>,
) -> i32 {
    if arg.is_null() || path.is_null() || out.is_null() {
        return -22;
    }
    *out = core::ptr::null_mut();
    let bytes = CStr::from_ptr(arg).to_bytes();
    let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
        let Some(pc) = decimal(bytes) else { return -22 };
        *out = pc as Addr;
        return 0;
    };
    if i >= 4096 || i + 1 == bytes.len() {
        return -22;
    }
    let module = core::slice::from_raw_parts_mut(path, i + 1);
    let Some((nul, dst)) = module.split_last_mut() else {
        return -22;
    };
    dst.copy_from_slice(&bytes[..i]);
    *nul = 0;
    let key = CStr::from_ptr(arg.add(i + 1));
    let addr = match resolve(path, key) {
        Ok(addr) => addr,
        Err(e) => return e,
    };
    *out = addr;
    if addr.is_null() {
        return -2;
    }
    0
}
