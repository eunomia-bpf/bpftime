// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_common::{Addr, Str};
use std::{ptr, slice};
type Buffer = *mut c_char;

#[no_mangle]
unsafe extern "C" fn ptx_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s))
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_compile(
    data: *const u64,
    n: usize,
    sm: Str,
    name: Str,
    guard: bool,
) -> Buffer {
    let invalid = data.is_null() || sm.is_null() || name.is_null();
    return_if!(invalid || n > isize::MAX as usize / 8, ptr::null_mut());
    let words = slice::from_raw_parts(data, n);
    patch::compile(words, CStr::from_ptr(sm), CStr::from_ptr(name), guard, "")
        .and_then(|s| CString::new(s).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

// Match snprintf truncation. The host retries incomplete JSON in a larger buffer.
unsafe fn copy(s: &str, out: Buffer, len: i32) -> i32 {
    return_if!(out.is_null() || len <= 0, 65);
    let out = slice::from_raw_parts_mut(out.cast(), len as usize);
    let n = s.len().min(out.len() - 1);
    out[..n].copy_from_slice(&s.as_bytes()[..n]);
    out[n] = 0;
    0
}

#[no_mangle]
unsafe extern "C" fn ptx_config(id: i32, len: i32, out: Buffer) {
    if let Some(cfg) = CONFIGS.get(id as usize) {
        copy(cfg, out, len);
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_process(id: i32, input: Str, len: i32, out: Buffer) -> i32 {
    return_if!(input.is_null() || out.is_null() || len <= 0, 65);
    let input = CStr::from_ptr(input).to_str().map_err(|_| 64);
    let result = input.and_then(|raw| patch::process(id as usize, raw));
    result.map_or_else(|e| e, |s| copy(&s, out, len))
}

pub(super) fn emit(ir: &CStr, sm: &CStr, name: &CStr, line: &str) -> String {
    extern "C" {
        fn ptx_emit(
            ir: Str,
            sm: Str,
            name: Str,
            line: *const u8,
            length: usize,
            out: Addr,
            write: unsafe extern "C" fn(Addr, *const u8, usize),
        );
    }
    unsafe extern "C" fn receive(out: Addr, data: *const u8, len: usize) {
        if let Ok(s) = std::str::from_utf8(std::slice::from_raw_parts(data, len)) {
            *out.cast::<String>() = compiled(s);
        }
    }
    let mut ptx = String::new();
    let out = (&raw mut ptx).cast();
    let ir = ir.as_ptr();
    let sm = sm.as_ptr();
    let name = name.as_ptr();
    unsafe { ptx_emit(ir, sm, name, line.as_ptr(), line.len(), out, receive) }
    ptx
}
