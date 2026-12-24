// SPDX-License-Identifier: MIT
use super::*;
use std::{ffi::c_void, ptr, slice};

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
    sm: *const c_char,
    name: *const c_char,
    _guard: bool, // Keep the host's existing C calling convention.
) -> *mut c_char {
    if data.is_null() || sm.is_null() || name.is_null() || n > isize::MAX as usize / 8 {
        return ptr::null_mut();
    }
    let words = slice::from_raw_parts(data, n);
    patch::compile(words, CStr::from_ptr(sm), CStr::from_ptr(name), "")
        .and_then(|s| CString::new(s).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

// Match snprintf truncation. The host retries incomplete JSON in a larger buffer.
unsafe fn copy(s: &str, out: *mut c_char, len: i32) -> i32 {
    if out.is_null() || len <= 0 {
        return 65;
    }
    let out = slice::from_raw_parts_mut(out.cast(), len as usize);
    let n = s.len().min(out.len() - 1);
    out[..n].copy_from_slice(&s.as_bytes()[..n]);
    out[n] = 0;
    0
}

#[no_mangle]
unsafe extern "C" fn ptx_config(id: i32, len: i32, out: *mut c_char) {
    if let Some(cfg) = CONFIGS.get(id as usize) {
        copy(cfg, out, len);
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_process(id: i32, input: *const c_char, len: i32, out: *mut c_char) -> i32 {
    if input.is_null() || out.is_null() || len <= 0 {
        return 65;
    }
    let input = CStr::from_ptr(input).to_str().map_err(|_| 64);
    let result = input.and_then(|raw| patch::process(id as usize, raw));
    result.map_or_else(|e| e, |s| copy(&s, out, len))
}

pub(super) fn emit(ir: &CStr, sm: &CStr, name: &CStr, sites: &str) -> Option<String> {
    extern "C" {
        fn ptx_emit(
            ir: *const c_char,
            sm: *const c_char,
            name: *const c_char,
            sites: *const u8,
            length: usize,
            out: *mut c_void,
            write: unsafe extern "C" fn(*mut c_void, *const u8, usize),
        );
    }
    unsafe extern "C" fn receive(out: *mut c_void, data: *const u8, len: usize) {
        if let Ok(s) = std::str::from_utf8(std::slice::from_raw_parts(data, len)) {
            *out.cast::<String>() = compiled(s);
        }
    }
    let mut ptx = String::new();
    let out = (&raw mut ptx).cast();
    let [ir, sm, name] = [ir, sm, name].map(CStr::as_ptr);
    unsafe { ptx_emit(ir, sm, name, sites.as_ptr(), sites.len(), out, receive) }
    (!ptx.is_empty()).then_some(ptx)
}
