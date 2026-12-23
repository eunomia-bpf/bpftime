// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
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
    return_if!(arg.is_null() || path.is_null() || out.is_null(), -22);
    unsafe { *out = core::ptr::null_mut() };
    let bytes = unsafe { CStr::from_ptr(arg) }.to_bytes();
    let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
        let Some(pc) = decimal(bytes) else { return -22 };
        unsafe { *out = pc as Addr };
        return 0;
    };
    return_if!(i >= 4096 || i + 1 == bytes.len(), -22);
    let module = unsafe { core::slice::from_raw_parts_mut(path, i + 1) };
    let (nul, dst) = some_or_return!(module.split_last_mut(), -22);
    dst.copy_from_slice(&bytes[..i]);
    *nul = 0;
    let key = unsafe { CStr::from_ptr(arg.add(i + 1)) };
    let addr = match resolve(path, key) {
        Ok(addr) => addr,
        Err(e) => return e,
    };
    unsafe { *out = addr };
    return_if!(addr.is_null(), -2);
    0
}
