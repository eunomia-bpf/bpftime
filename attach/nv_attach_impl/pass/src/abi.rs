// SPDX-License-Identifier: MIT
use super::*;
use std::{ptr, slice};

#[no_mangle]
unsafe extern "C" fn ptx_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s))
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_process_v2(
    id: i32,
    meta: *const c_char,
    meta_len: usize,
    ptx: *const c_char,
    ptx_len: usize,
    out: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() || (meta.is_null() && meta_len > 0) || (ptx.is_null() && ptx_len > 0) {
        return -65;
    }
    *out_len = 0;
    let meta: &[u8] = if meta_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(meta.cast::<u8>(), meta_len)
    };
    let ptx: &[u8] = if ptx_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptx.cast::<u8>(), ptx_len)
    };
    let (Ok(meta), Ok(ptx)) = (std::str::from_utf8(meta), std::str::from_utf8(ptx)) else {
        return -64;
    };
    let Ok((target, words)) = parse_meta(meta) else {
        return -64;
    };
    match patch::process_raw(id as usize, ptx, &target, &words) {
        Ok(None) => 0,
        Ok(Some(patched)) => {
            *out_len = patched.len();
            if out.is_null() || out_cap <= patched.len() {
                return 2;
            }
            ptr::copy_nonoverlapping(patched.as_ptr(), out.cast::<u8>(), patched.len());
            *out.add(patched.len()) = 0;
            1
        }
        Err(code) => -code,
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_compile(
    data: *const u64,
    n: usize,
    sm: *const c_char,
    name: *const c_char,
    guard: bool,
) -> *mut c_char {
    if data.is_null() || sm.is_null() || name.is_null() || n > isize::MAX as usize / 8 {
        return ptr::null_mut();
    }
    let words = slice::from_raw_parts(data, n);
    patch::compile(words, CStr::from_ptr(sm), CStr::from_ptr(name), guard, "")
        .and_then(|s| CString::new(s).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

// Match snprintf truncation. The host retries incomplete JSON in a larger buffer.
fn copy(s: &str, out: &mut [u8]) {
    let n = s.len().min(out.len() - 1);
    out[..n].copy_from_slice(&s.as_bytes()[..n]);
    out[n] = 0;
}

#[no_mangle]
unsafe extern "C" fn ptx_config(id: i32, len: i32, out: *mut c_char) {
    if len <= 0 || out.is_null() {
        return;
    }
    if let Some(cfg) = CONFIGS.get(id as usize) {
        copy(cfg, slice::from_raw_parts_mut(out.cast(), len as usize))
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_process(id: i32, input: *const c_char, len: i32, out: *mut c_char) -> i32 {
    if input.is_null() || out.is_null() || len <= 0 {
        return 65;
    }
    let Ok(raw) = CStr::from_ptr(input).to_str() else {
        return 64;
    };
    match patch::process(id as usize, raw) {
        Ok(s) => {
            copy(&s, slice::from_raw_parts_mut(out.cast(), len as usize));
            0
        }
        Err(e) => e,
    }
}

pub(super) fn emit(ir: &CStr, sm: &CStr, name: &CStr, line: &str) -> String {
    extern "C" {
        fn ptx_emit(
            ir: *const c_char,
            sm: *const c_char,
            name: *const c_char,
            line: *const u8,
            length: usize,
            out: *mut std::ffi::c_void,
            write: unsafe extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
        );
    }
    unsafe extern "C" fn receive(out: *mut std::ffi::c_void, data: *const u8, len: usize) {
        if let Ok(s) = std::str::from_utf8(std::slice::from_raw_parts(data, len)) {
            *out.cast::<String>() = compiled(s);
        }
    }
    let mut ptx = String::new();
    unsafe {
        ptx_emit(
            ir.as_ptr(),
            sm.as_ptr(),
            name.as_ptr(),
            line.as_ptr(),
            line.len(),
            (&raw mut ptx).cast(),
            receive,
        )
    }
    ptx
}
