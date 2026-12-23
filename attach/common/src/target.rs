// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use core::ffi::CStr;

pub fn decimal(bytes: &[u8]) -> Option<usize> {
    bytes.first()?.is_ascii_digit().then_some(())?;
    core::str::from_utf8(bytes).ok()?.parse().ok()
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
